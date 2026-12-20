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
        let ph = 210;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        // Left column: capture source, title, library and the record control (both modes).
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        c.txt(48, top + 8, 300, "Capture source", 15, true, WHITE);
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
        let show_n = self.cap_sources.len().min(3);
        for i in 0..show_n {
            let src = &self.cap_sources[i];
            let label: String = src.label.chars().take(52).collect();
            self.btn(
                c,
                48,
                top + 30 + i as i32 * 22,
                lw - 48,
                20,
                &format!("cap_src:{i}"),
                &label,
                if i == self.cap_idx { 2 } else { 0 },
            );
        }
        if show_n == 0 {
            c.txt(
                48,
                top + 34,
                lw - 48,
                "No capture sources found. Press Refresh.",
                13,
                false,
                MUTED,
            );
        }
        // Capture-engine mode: what the recording engine follows. It sits beside the source
        // list because it decides how the selected source is captured.
        c.txt(48, top + 98, 90, "Mode", 13, true, WHITE);
        for (i, engine_mode) in crate::capture::CaptureMode::all().into_iter().enumerate() {
            self.btn(
                c,
                150 + i as i32 * 136,
                top + 96,
                130,
                22,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                if self.cap_mode == engine_mode { 2 } else { 0 },
            );
        }
        c.txt(48, top + 120, 90, "Title", 13, true, WHITE);
        let title = self.cap_title.clone();
        self.cap_field(
            c,
            150,
            top + 118,
            lw - 150,
            22,
            "capedit:",
            &title,
            "Stream Capture",
        );
        c.txt(48, top + 142, 90, "Library", 13, true, WHITE);
        self.btn(
            c,
            150,
            top + 140,
            120,
            22,
            "cap_cat:movie",
            "Movies",
            if !self.cap_is_tv { 2 } else { 0 },
        );
        self.btn(
            c,
            278,
            top + 140,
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
        c.txt(48, top + 164, lw - 48, &status_line, 11, false, SOFT);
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
                top + 114,
                col,
                "cap_camfx",
                "AI camera effects",
                cam_fx,
            );
            self.toggle(
                c,
                mx,
                top + 114,
                col,
                "cap_micfx",
                "AI microphone effects",
                mic_fx,
            );
            c.txt(lx, top + 158, 200, "Encoder tuning", 13, true, WHITE);
            let bw = (fw - 18) / 4;
            for (i, s) in ["Auto", "Speed", "Quality", "Low latency"]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    lx + i as i32 * (bw + 6),
                    top + 174,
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

        // The Capture Studio and Macro Pad widgets: the two Dazzle widgets this
        // product owns, drawn live from the state the workspace drives. They sit
        // in the band between the recording settings and the shared strip.
        let ws_y = band_y + band_h + 4;
        let ws_h = (h - 212) - ws_y - 4;
        let ws_gap = 12;
        let cs_w = ((w - 48 - ws_gap) * 58) / 100;
        let pad_x = 24 + cs_w + ws_gap;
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
        c.txt(40, ws_y + 6, 190, "Capture studio", 14, true, WHITE);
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
        let mode_w = 130;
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
            mode_x - 190,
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
                "frame_rate" => ("30", 64),
                "bitrate" => ("8000", 76),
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
            46,
            22,
            "cs_cfr",
            "CFR",
            if cs_cfr { 2 } else { 0 },
        );
        self.btn(
            c,
            field_x + 52,
            field_y,
            90,
            22,
            "cs_multi",
            "Multi audio",
            if cs_multi { 2 } else { 0 },
        );
        let rec_x = 24 + cs_w - 16 - 232;
        self.btn(
            c,
            rec_x,
            field_y,
            74,
            22,
            "cs_record",
            if cs_recording { "Stop rec" } else { "Record" },
            if cs_recording { 1 } else { 0 },
        );
        self.btn(
            c,
            rec_x + 80,
            field_y,
            74,
            22,
            "cs_stream",
            if cs_streaming { "Stop str" } else { "Stream" },
            if cs_streaming { 1 } else { 0 },
        );
        self.btn(c, rec_x + 160, field_y, 72, 22, "cs_clip", "Save clip", 0);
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
        cx += 12;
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
            Some(receipt) => format!("last clip {} s", receipt.requested_seconds),
            None => "no clip saved".to_string(),
        };
        c.txt(
            40,
            ws_y + 112,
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

        // ----- Macro Pad -----------------------------------------------------
        let pad_mode = self.stream_deck.mode();
        let pad_grid = self.stream_deck.grid_size();
        let pad_keys = self.stream_deck.keys().to_vec();
        let pad_on_air = self
            .stream_deck
            .tallies()
            .iter()
            .filter(|t| {
                **t == crate::dazzle_capture_studio_widgets::TallyState::OnAir
            })
            .count();
        let pad_playbooks: Vec<String> = self.stream_deck.playbooks().to_vec();
        let pad_clip_window = self.stream_deck.clip_window_seconds();
        let pad_last_clip = self.stream_deck.last_clip().cloned();

        c.panel(pad_x, ws_y, pad_w, ws_h, 14, PANEL, LINE);
        c.txt(
            pad_x + 16,
            ws_y + 6,
            pad_w - 32,
            &format!(
                "Macro pad · {} · {}×{} grid",
                pad_mode.label(),
                pad_grid.0,
                pad_grid.1
            ),
            14,
            true,
            WHITE,
        );
        let pad_cols = pad_grid.1.max(1);
        let key_gap = 4;
        let key_h = 22;
        let key_w = (pad_w - 32 - (pad_cols as i32 - 1) * key_gap) / pad_cols as i32;
        for key in &pad_keys {
            let row = key.index / pad_cols;
            let col = key.index % pad_cols;
            let kx = pad_x + 16 + col as i32 * (key_w + key_gap);
            let ky = ws_y + 26 + row as i32 * (key_h + key_gap);
            if ky + key_h > ws_y + ws_h {
                break;
            }
            let tally = self
                .stream_deck
                .tally(key.index)
                .unwrap_or(crate::dazzle_capture_studio_widgets::TallyState::Off);
            let hot =
                self.hit(c, kx, ky, key_w, key_h, &format!("pad_key:{}", key.index));
            let bg = match tally {
                crate::dazzle_capture_studio_widgets::TallyState::OnAir => 0x6e2430,
                crate::dazzle_capture_studio_widgets::TallyState::Preview => 0x5e4322,
                crate::dazzle_capture_studio_widgets::TallyState::Off => FIELD,
            };
            c.panel(
                kx,
                ky,
                key_w,
                key_h,
                6,
                if hot {
                    mix(bg, 0x99fbff, 0.18)
                } else {
                    bg
                },
                if hot { CYAN } else { 0x2b4056 },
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
        let pad_pb_note = if pad_playbooks.is_empty() {
            "no playbooks".to_string()
        } else {
            pad_playbooks.join(", ")
        };
        let pad_clip_note = match &pad_last_clip {
            Some(receipt) => format!("{} s clip", receipt.requested_seconds),
            None => "no clip".to_string(),
        };
        c.txt(
            pad_x + 16,
            ws_y + 106,
            pad_w - 32,
            &format!(
                "{pad_pb_note} · {} s window · {} on air · {}",
                pad_clip_window, pad_on_air, pad_clip_note
            ),
            11,
            false,
            SOFT,
        );

        // Shared control strip: automation, AI assistance and the upscaling pipeline.
        // Anchored above the status bar, below the widget band.
        let strip_y = h - 212;
        let gw = (w - 96) / 3;
        let iw = gw - 32;
        for gx in [24, 24 + gw + 24, 24 + 2 * (gw + 24)] {
            c.panel(gx, strip_y, gw, 160, 14, PANEL, LINE);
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
