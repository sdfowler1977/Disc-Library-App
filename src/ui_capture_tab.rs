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
        let ph = 204;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        // Left column: capture source, title, library and the record control (both modes).
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        c.txt(48, top + 8, 220, "Capture source", 15, true, WHITE);
        let src_pages = self.cap_sources.len().div_ceil(4).max(1);
        self.cap_src_page = self.cap_src_page.min(src_pages - 1);
        if src_pages > 1 {
            self.btn(c, 24 + lw - 216, top + 4, 24, 24, "cap_src_prev", "<", 0);
            c.center(
                24 + lw - 190,
                top + 4,
                40,
                24,
                &format!("{}/{}", self.cap_src_page + 1, src_pages),
                11,
                false,
                SOFT,
            );
            self.btn(c, 24 + lw - 148, top + 4, 24, 24, "cap_src_next", ">", 0);
        }
        self.btn(
            c,
            24 + lw - 120,
            top + 4,
            96,
            24,
            "capture_refresh",
            "Refresh",
            0,
        );
        let page_start = self.cap_src_page * 4;
        let page_end = (page_start + 4).min(self.cap_sources.len());
        let src_bw = (lw - 56) / 2;
        for (slot, i) in (page_start..page_end).enumerate() {
            let src = &self.cap_sources[i];
            let label: String = src.label.chars().take(28).collect();
            let col = (slot % 2) as i32;
            let row = (slot / 2) as i32;
            self.btn(
                c,
                48 + col * (src_bw + 8),
                top + 32 + row * 28,
                src_bw,
                24,
                &format!("cap_src:{i}"),
                &label,
                if i == self.cap_idx { 2 } else { 0 },
            );
        }
        if self.cap_sources.is_empty() {
            c.txt(
                48,
                top + 36,
                lw - 48,
                "No capture sources found. Press Refresh.",
                13,
                false,
                MUTED,
            );
        }
        // Capture-engine mode: what the recording engine follows. It sits beside the source
        // list because it decides how the selected source is captured.
        c.txt(48, top + 92, 90, "Mode", 13, true, WHITE);
        for (i, engine_mode) in crate::capture::CaptureMode::all().into_iter().enumerate() {
            self.btn(
                c,
                150 + i as i32 * 136,
                top + 90,
                130,
                22,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                if self.cap_mode == engine_mode { 2 } else { 0 },
            );
        }
        c.txt(48, top + 116, 90, "Title", 13, true, WHITE);
        let title = self.cap_title.clone();
        self.cap_field(
            c,
            150,
            top + 114,
            lw - 150,
            22,
            "capedit:",
            &title,
            "Stream Capture",
        );
        c.txt(48, top + 140, 90, "Library", 13, true, WHITE);
        self.btn(
            c,
            150,
            top + 138,
            120,
            22,
            "cap_cat:movie",
            "Movies",
            if !self.cap_is_tv { 2 } else { 0 },
        );
        self.btn(
            c,
            278,
            top + 138,
            120,
            22,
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
        c.txt(48, top + 162, lw - 48, &status_line, 11, false, SOFT);
        self.btn(
            c,
            48,
            top + 176,
            lw - 48,
            22,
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
            // The compressed panel leaves the studio controls two fields per
            // row; every control stays above the recording settings band.
            let col = (fw - 8) / 2;
            let lx = rx + 24;
            let mx = lx + col + 8;
            c.txt(lx, top + 8, fw, "Studio", 15, true, WHITE);
            c.txt(lx, top + 28, col, "Scene", 13, true, WHITE);
            c.txt(mx, top + 28, col, "Source layers", 13, true, WHITE);
            let scene = self.edit.extra.capture_scene.clone();
            self.cap_field(
                c,
                lx,
                top + 44,
                col,
                22,
                "capedit:scene",
                &scene,
                "Main scene",
            );
            let layers = self.edit.extra.capture_layers.clone();
            self.cap_field(
                c,
                mx,
                top + 44,
                col,
                22,
                "capedit:layers",
                &layers,
                "Screen;Audio;Camera",
            );
            c.txt(lx, top + 70, col, "Stream output", 13, true, WHITE);
            c.txt(mx, top + 70, col, "Capture card", 13, true, WHITE);
            let stream = self.edit.extra.capture_stream.clone();
            self.cap_field(
                c,
                lx,
                top + 86,
                col,
                22,
                "capedit:stream",
                &stream,
                "Local file only",
            );
            let card = self.edit.extra.capture_card.clone();
            self.cap_field(
                c,
                mx,
                top + 86,
                col,
                22,
                "capedit:card",
                &card,
                "Any input device",
            );
            self.toggle(
                c,
                lx,
                top + 112,
                col,
                "cap_camfx",
                "AI camera effects",
                cam_fx,
            );
            self.toggle(
                c,
                mx,
                top + 112,
                col,
                "cap_micfx",
                "AI microphone effects",
                mic_fx,
            );
            c.txt(lx, top + 154, 200, "Encoder tuning", 13, true, WHITE);
            let bw = (fw - 18) / 4;
            for (i, s) in ["Auto", "Speed", "Quality", "Low latency"]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    lx + i as i32 * (bw + 6),
                    top + 170,
                    bw,
                    24,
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
        let band_h = 62;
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
        let row_y = band_y + 32;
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

        // The Capture Studio and Macro Pad widgets, drawn live from the state
        // the workspace drives. They sit between the recording settings band
        // and the shared control strip.
        let strip_y = h - 200;
        let ws_y = band_y + band_h + 4;
        let ws_h = (strip_y - ws_y - 4).max(120);
        let ws_gap = 12;
        // The workspace row carries three widgets: the Capture Studio, the
        // audio mastering panel and the Macro Pad.
        let ws_avail = w - 48 - 2 * ws_gap;
        let cs_w = (ws_avail * 48) / 100;
        let am_x = 24 + cs_w + ws_gap;
        let am_w = (ws_avail * 26) / 100;
        let pad_x = am_x + am_w + ws_gap;
        let pad_w = (w - 24) - pad_x;

        // ----- Capture Studio ------------------------------------------------
        let cs_mode = self.capture_studio.mode();
        let cs_sel = self.capture_studio.selected_source_index();
        let cs_count = self.capture_studio.source_count();
        let cs_sel_name: String = self
            .capture_studio
            .sources()
            .get(cs_sel)
            .map(|s| s.name.clone())
            .unwrap_or_default();
        let cs_codec = self.capture_studio.codec();
        let cs_cfr = self.capture_studio.constant_frame_rate();
        let cs_multi = self.capture_studio.multi_track_audio();
        let cs_track_count = self.capture_studio.audio_tracks().len();
        let cs_transition = self.capture_studio.transition();
        let cs_retention = self.capture_studio.retention_window_seconds();
        let cs_recording = self.capture_studio.recording();
        let cs_streaming = self.capture_studio.streaming();
        let cs_frame_rate = self.capture_studio.frame_rate();
        let cs_bitrate = self.capture_studio.bitrate_kbps();
        let cs_last_clip = self.capture_studio.last_clip().cloned();

        c.panel(24, ws_y, cs_w, ws_h, 14, PANEL, LINE);
        c.txt(40, ws_y + 6, 190, "Capture Studio", 14, true, WHITE);
        let cs_live = if cs_recording {
            "● REC      "
        } else if cs_streaming {
            "● STREAM   "
        } else {
            ""
        };
        c.txt(
            236,
            ws_y + 7,
            cs_w - 276,
            &format!("{cs_live}{} mode", cs_mode.label()),
            11,
            false,
            if cs_recording || cs_streaming {
                AMBER
            } else {
                SOFT
            },
        );
        // The studio's own source list, walked one entry at a time and
        // rescanned from the live capture inputs.
        let src_y = ws_y + 26;
        self.btn(c, 40, src_y, 28, 24, "cs_src_prev", "<", 0);
        self.btn(c, 72, src_y, 28, 24, "cs_src_next", ">", 0);
        self.btn(c, 104, src_y, 70, 24, "cs_rescan", "Rescan", 0);
        let mode_w = 120;
        let mode_x = 24 + cs_w - 16 - mode_w;
        self.btn(
            c,
            mode_x,
            src_y,
            mode_w,
            24,
            "cs_mode",
            cs_mode.label(),
            if cs_mode == crate::dazzle_capture_studio_widgets::ProductMode::Professional {
                2
            } else {
                0
            },
        );
        c.txt(
            182,
            src_y + 5,
            (mode_x - 190).max(40),
            &format!("{cs_sel_name}   ·   {cs_count} sources"),
            12,
            false,
            SOFT,
        );
        // The frame rate and bitrate the declaration's text controls bind, the
        // constant-frame-rate and multi-track-audio switches and the transport.
        let field_y = ws_y + 56;
        let mut field_x = 40;
        for field in crate::dazzle_capture_studio_widgets::CAPTURE_STUDIO_FIELDS
            .iter()
            .copied()
        {
            let buf: String = match field {
                "frame_rate" => self.cs_frame_rate_buf.clone(),
                "bitrate" => self.cs_bitrate_buf.clone(),
                _ => String::new(),
            };
            let (placeholder, fw) = match field {
                "frame_rate" => ("30", 58),
                "bitrate" => ("8000", 70),
                _ => ("", 60),
            };
            self.cap_field(
                c,
                field_x,
                field_y,
                fw,
                22,
                &format!("capedit:cs_{field}"),
                &buf,
                placeholder,
            );
            field_x += fw + 6;
        }
        self.btn(
            c,
            field_x,
            field_y,
            44,
            22,
            "cs_cfr",
            "CFR",
            if cs_cfr { 2 } else { 0 },
        );
        self.btn(
            c,
            field_x + 48,
            field_y,
            84,
            22,
            "cs_multi",
            "Multi audio",
            if cs_multi { 2 } else { 0 },
        );
        let rec_x = 24 + cs_w - 16 - 224;
        self.btn(
            c,
            rec_x,
            field_y,
            70,
            22,
            "cs_record",
            if cs_recording { "Stop rec" } else { "Record" },
            if cs_recording { 1 } else { 0 },
        );
        self.btn(
            c,
            rec_x + 76,
            field_y,
            70,
            22,
            "cs_stream",
            if cs_streaming { "Stop str" } else { "Stream" },
            if cs_streaming { 1 } else { 0 },
        );
        self.btn(c, rec_x + 152, field_y, 72, 22, "cs_clip", "Save clip", 0);
        // The codec and the scene transition.
        let enc_y = ws_y + 84;
        let mut cx = 40;
        for (codec, label) in [
            (
                crate::dazzle_capture_studio_widgets::VideoCodec::H264,
                "H.264",
            ),
            (
                crate::dazzle_capture_studio_widgets::VideoCodec::Hevc,
                "HEVC",
            ),
            (crate::dazzle_capture_studio_widgets::VideoCodec::Av1, "AV1"),
        ] {
            self.btn(
                c,
                cx,
                enc_y,
                50,
                24,
                &format!("cs_codec:{}", codec.label()),
                label,
                if cs_codec == codec { 2 } else { 0 },
            );
            cx += 54;
        }
        cx += 10;
        for (transition, label) in [
            (
                crate::dazzle_capture_studio_widgets::SceneTransition::Cut,
                "Cut",
            ),
            (
                crate::dazzle_capture_studio_widgets::SceneTransition::Fade,
                "Fade",
            ),
            (
                crate::dazzle_capture_studio_widgets::SceneTransition::Swipe,
                "Swipe",
            ),
            (
                crate::dazzle_capture_studio_widgets::SceneTransition::LumaWipe,
                "Luma wipe",
            ),
        ] {
            let tw = if label == "Luma wipe" { 74 } else { 46 };
            self.btn(
                c,
                cx,
                enc_y,
                tw,
                24,
                &format!("cs_transition:{}", transition.label()),
                label,
                if cs_transition == transition { 2 } else { 0 },
            );
            cx += tw + 4;
        }
        let cs_clip_note = match &cs_last_clip {
            Some(receipt) => format!(
                "last clip {} s ({} pkts)",
                receipt.requested_seconds, receipt.packet_count
            ),
            None => "no clip saved".to_string(),
        };
        c.txt(
            40,
            ws_y + ws_h - 18,
            cs_w - 56,
            &format!(
                "{} · {} fps · {} kbps · {} s replay · {} audio tracks · {}",
                cs_codec.label().to_uppercase(),
                cs_frame_rate,
                cs_bitrate,
                cs_retention,
                cs_track_count,
                cs_clip_note
            ),
            11,
            false,
            SOFT,
        );

        // ----- Audio Mastering -----------------------------------------------
        // The mastering widget: a real soundtrack the user loads, the EBU R128
        // measurement, the persisted delivery target and the mastered result.
        let am_inner_x = am_x + 12;
        let am_inner_w = (am_w - 24).max(120);
        c.panel(am_x, ws_y, am_w, ws_h, 14, PANEL, LINE);
        c.txt(
            am_inner_x,
            ws_y + 6,
            (am_inner_w - 68).max(40),
            "Audio Mastering",
            13,
            true,
            WHITE,
        );
        self.btn(
            c,
            am_x + am_w - 12 - 56,
            ws_y + 4,
            56,
            22,
            "am_export",
            "Export",
            0,
        );
        let am_source_buf = self.am_source_buf.clone();
        self.cap_field(
            c,
            am_inner_x,
            ws_y + 30,
            (am_inner_w - 72).max(60),
            22,
            "capedit:am_source",
            &am_source_buf,
            "soundtrack.wav",
        );
        self.btn(
            c,
            am_inner_x + am_inner_w - 60,
            ws_y + 30,
            60,
            22,
            "am_load",
            "Load",
            0,
        );
        let mut arr_x = am_inner_x;
        for (arrangement, label) in [
            ("source", "Src"),
            ("mono", "Mono"),
            ("stereo", "Ster"),
            ("surround_five", "5ch"),
            ("surround_seven", "7ch"),
        ] {
            let selected = self.audio_mastering.arrangement_name() == arrangement;
            self.btn(
                c,
                arr_x,
                ws_y + 56,
                46,
                22,
                &format!("am_arrangement:{arrangement}"),
                label,
                if selected { 2 } else { 0 },
            );
            arr_x += 50;
        }
        let mut lfr_x = am_inner_x;
        for (routing, label) in [
            ("drop", "Drop"),
            ("to_surround", "To surr"),
            ("to_front", "To front"),
        ] {
            let selected = self.audio_mastering.low_frequency_name() == routing;
            self.btn(
                c,
                lfr_x,
                ws_y + 82,
                62,
                22,
                &format!("am_low_frequency:{routing}"),
                label,
                if selected { 2 } else { 0 },
            );
            lfr_x += 66;
        }
        self.btn(c, lfr_x, ws_y + 82, 56, 22, "am_save", "Save", 0);
        let am_target_buf = self.am_target_buf.clone();
        self.cap_field(
            c,
            am_inner_x,
            ws_y + 108,
            64,
            22,
            "capedit:am_target",
            &am_target_buf,
            "-16",
        );
        self.btn(c, am_inner_x + 68, ws_y + 108, 36, 22, "am_target_set", "Set", 0);
        self.btn(
            c,
            am_inner_x + 108,
            ws_y + 108,
            68,
            22,
            "am_measure",
            "Measure",
            0,
        );
        self.btn(
            c,
            am_inner_x + 180,
            ws_y + 108,
            60,
            22,
            "am_master",
            "Master",
            0,
        );
        let am_status = self
            .audio_mastering
            .status_lines()
            .first()
            .cloned()
            .unwrap_or_default();
        c.txt(
            am_inner_x,
            ws_y + ws_h - 16,
            am_inner_w,
            &am_status,
            10,
            false,
            SOFT,
        );

        // ----- Macro Pad -----------------------------------------------------
        let pad_mode = self.stream_deck.mode();
        let pad_grid = self.stream_deck.grid_size();
        let pad_keys = self.stream_deck.keys().to_vec();
        let pad_on_air = self
            .stream_deck
            .tallies()
            .iter()
            .filter(|t| **t == crate::dazzle_capture_studio_widgets::TallyState::OnAir)
            .count();
        let pad_selected_pb = self
            .stream_deck
            .selected_playbook()
            .map(str::to_owned)
            .unwrap_or_else(|| "No playbooks".to_owned());
        let pad_clip_buf = self.pad_clip_window_buf.clone();
        let pad_selected_key = self
            .pad_selected_key
            .min(pad_keys.len().saturating_sub(1));
        self.pad_selected_key = pad_selected_key;
        let cmds = crate::dazzle_capture_studio_widgets::PAD_KEY_COMMANDS;
        let selected_cmd = cmds[self.pad_cmd_idx % cmds.len()];

        c.panel(pad_x, ws_y, pad_w, ws_h, 14, PANEL, LINE);
        let pad_inner_x = pad_x + 12;
        let pad_inner_w = (pad_w - 24).max(160);
        let pad_mode_w = 88;
        let pad_mode_x = pad_x + pad_w - 12 - pad_mode_w;
        self.btn(
            c,
            pad_mode_x,
            ws_y + 4,
            pad_mode_w,
            22,
            "pad_mode",
            pad_mode.label(),
            if pad_mode == crate::dazzle_capture_studio_widgets::ProductMode::Professional {
                2
            } else {
                0
            },
        );
        // Compute grid pagination so every key in any grid dimension is reachable.
        let ctrl_block_h = 72;
        let grid_top = ws_y + 28;
        let grid_avail_h = (ws_h - 30 - ctrl_block_h).max(22);
        let key_gap = 4;
        let key_h = 22;
        let visible_rows = ((grid_avail_h + key_gap) / (key_h + key_gap)).max(1) as usize;
        let max_cols_fit = ((pad_inner_w + key_gap) / (56 + key_gap)).max(1) as usize;
        let visible_cols = pad_grid.1.max(1).min(max_cols_fit);
        let per_page = (visible_rows * visible_cols).max(1);
        let key_pages = pad_keys.len().div_ceil(per_page).max(1);
        self.pad_key_page = self.pad_key_page.min(key_pages - 1);
        let page_x = pad_mode_x - 84;
        if key_pages > 1 {
            self.btn(c, page_x, ws_y + 4, 22, 22, "pad_page_prev", "<", 0);
            c.center(
                page_x + 24,
                ws_y + 4,
                32,
                22,
                &format!("{}/{}", self.pad_key_page + 1, key_pages),
                11,
                false,
                SOFT,
            );
            self.btn(c, page_x + 58, ws_y + 4, 22, 22, "pad_page_next", ">", 0);
        }
        c.txt(
            pad_inner_x,
            ws_y + 6,
            (page_x - pad_inner_x - 4).max(80),
            &format!("Macro Pad · {}×{}", pad_grid.0, pad_grid.1),
            14,
            true,
            WHITE,
        );
        let key_w = ((pad_inner_w - (visible_cols as i32 - 1) * key_gap) / visible_cols as i32)
            .max(24);
        let key_start = self.pad_key_page * per_page;
        for (slot, key) in pad_keys.iter().skip(key_start).take(per_page).enumerate() {
            let row = slot / visible_cols;
            let col = slot % visible_cols;
            let kx = pad_inner_x + col as i32 * (key_w + key_gap);
            let ky = grid_top + row as i32 * (key_h + key_gap);
            let tally = self
                .stream_deck
                .tally(key.index)
                .unwrap_or(crate::dazzle_capture_studio_widgets::TallyState::Off);
            let hot = self.hit(c, kx, ky, key_w, key_h, &format!("pad_key:{}", key.index));
            let selected = key.index == pad_selected_key;
            let bg = match tally {
                crate::dazzle_capture_studio_widgets::TallyState::OnAir => 0x6e2430,
                crate::dazzle_capture_studio_widgets::TallyState::Preview => 0x5e4322,
                crate::dazzle_capture_studio_widgets::TallyState::Off => FIELD,
            };
            let border = if hot {
                CYAN
            } else if selected {
                AMBER
            } else {
                0x2b4056
            };
            c.panel(
                kx,
                ky,
                key_w,
                key_h,
                6,
                if hot { mix(bg, 0x99fbff, 0.18) } else { bg },
                border,
            );
            c.center(
                kx + 3,
                ky,
                key_w - 6,
                key_h,
                &key.label,
                11,
                false,
                if tally == crate::dazzle_capture_studio_widgets::TallyState::Off {
                    WHITE
                } else {
                    DARK
                },
            );
        }
        // Row A: Key command assignment (select key, pick command, assign).
        let ctrl_y = ws_y + ws_h - ctrl_block_h;
        let assign_w = 58;
        let assign_x = pad_x + pad_w - 12 - assign_w;
        self.btn(c, pad_inner_x, ctrl_y, 20, 20, "pad_sel_prev", "<", 0);
        c.center(
            pad_inner_x + 22,
            ctrl_y,
            34,
            20,
            &format!("K{}", pad_selected_key + 1),
            11,
            true,
            WHITE,
        );
        self.btn(c, pad_inner_x + 58, ctrl_y, 20, 20, "pad_sel_next", ">", 0);
        let cmd_x = pad_inner_x + 84;
        self.btn(c, cmd_x, ctrl_y, 20, 20, "pad_cmd_prev", "<", 0);
        let cmd_next_x = assign_x - 26;
        c.center(
            cmd_x + 22,
            ctrl_y,
            (cmd_next_x - (cmd_x + 24)).max(40),
            20,
            selected_cmd,
            11,
            false,
            SOFT,
        );
        self.btn(c, cmd_next_x, ctrl_y, 20, 20, "pad_cmd_next", ">", 0);
        self.btn(c, assign_x, ctrl_y, assign_w, 20, "pad_assign", "Assign", 2);

        // Row B: Declared playbook list selector and Run Playbook trigger.
        let pb_y = ctrl_y + 24;
        let run_pb_w = 96;
        let run_pb_x = pad_x + pad_w - 12 - run_pb_w;
        c.txt(pad_inner_x, pb_y + 3, 58, "Playbook", 11, true, SOFT);
        let pb_prev_x = pad_inner_x + 60;
        let pb_next_x = run_pb_x - 26;
        self.btn(c, pb_prev_x, pb_y, 20, 20, "pad_pb_prev", "<", 0);
        c.center(
            pb_prev_x + 22,
            pb_y,
            (pb_next_x - (pb_prev_x + 24)).max(40),
            20,
            &pad_selected_pb,
            11,
            false,
            WHITE,
        );
        self.btn(c, pb_next_x, pb_y, 20, 20, "pad_pb_next", ">", 0);
        self.btn(
            c,
            run_pb_x,
            pb_y,
            run_pb_w,
            20,
            "pad_run_playbook",
            "Run playbook",
            0,
        );

        // Row C: Clip-window stepper (uncapped positive seconds), Instant Clip,
        // and live tally count.
        let clip_y = ctrl_y + 48;
        c.txt(pad_inner_x, clip_y + 3, 30, "Clip", 11, true, SOFT);
        self.btn(c, pad_inner_x + 32, clip_y, 20, 20, "pad_clip_less", "-", 0);
        self.cap_field(
            c,
            pad_inner_x + 56,
            clip_y,
            58,
            20,
            "capedit:pad_clip_window",
            &pad_clip_buf,
            "60",
        );
        self.btn(c, pad_inner_x + 118, clip_y, 20, 20, "pad_clip_more", "+", 0);
        self.btn(
            c,
            pad_inner_x + 144,
            clip_y,
            88,
            20,
            "pad_instant_clip",
            "Instant clip",
            1,
        );
        let pad_clip_note = match self.stream_deck.last_clip() {
            Some(receipt) => format!(" · {}s", receipt.requested_seconds),
            None => String::new(),
        };
        c.txt(
            pad_inner_x + 238,
            clip_y + 3,
            (pad_x + pad_w - 12 - (pad_inner_x + 238)).max(40),
            &format!("{pad_on_air} on air{pad_clip_note}"),
            11,
            false,
            SOFT,
        );

        // Shared control strip: automation, AI assistance and the upscaling pipeline.
        // Anchored above the status bar, below the widget band.
        let gw = (w - 96) / 3;
        let iw = gw - 32;
        for gx in [24, 24 + gw + 24, 24 + 2 * (gw + 24)] {
            c.panel(gx, strip_y, gw, 150, 14, PANEL, LINE);
        }
        let ix = 24 + 16;
        c.txt(ix, strip_y + 8, iw, "Automation", 14, true, WHITE);
        self.toggle(
            c,
            ix,
            strip_y + 30,
            iw,
            "capautorec",
            "Start recording automatically",
            self.edit.extra.capture_auto_record,
        );
        self.toggle(
            c,
            ix,
            strip_y + 68,
            iw,
            "auto",
            design::AUTO_START_ON_INSERT,
            self.edit.auto,
        );
        self.toggle(
            c,
            ix,
            strip_y + 106,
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
        c.txt(ix, strip_y + 8, iw, "AI assistance", 14, true, WHITE);
        self.toggle(
            c,
            ix,
            strip_y + 30,
            iw,
            "aifx",
            "Enable AI assistance",
            self.edit.extra.ai_assist,
        );
        c.txt(
            ix,
            strip_y + 70,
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
                strip_y + 92,
                bw,
                28,
                &format!("mode{i}"),
                s,
                if mode == i { 2 } else { 0 },
            )
        }
        c.txt(
            ix,
            strip_y + 126,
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
        c.txt(ix, strip_y + 8, iw, "Upscaling pipeline", 14, true, WHITE);
        let bw = (iw - 16) / 3;
        for (i, (s, n)) in [("Source", 0), ("1080p", 1080), ("4K", 2160)]
            .iter()
            .enumerate()
        {
            self.btn(
                c,
                ix + i as i32 * (bw + 8),
                strip_y + 30,
                bw,
                30,
                &format!("size{n}"),
                s,
                if self.edit.height == *n { 2 } else { 0 },
            )
        }
        self.toggle(
            c,
            ix,
            strip_y + 74,
            iw,
            "hw",
            "Prefer hardware encoding",
            self.edit.hw,
        );
    }
}
