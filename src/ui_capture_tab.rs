// The Basic Mode Capture tab: clean, hands-free capture with Standard MP4 default,
// flush segmented controls, zero label clipping, and live Capture Studio + Macro Pad bindings.
// Included inside ui.rs; shares the unified pro studio design language.
impl App {
    /// A compact recessed text input field for capture & studio settings.
    /// Clicking it routes keyboard input (see App::input) through `cap_editing`.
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
            4,
            FIELD,
            if editing {
                CYAN
            } else if hot {
                LINE_HI
            } else {
                LINE
            },
        );
        c.txt(
            x + 8,
            y + (h - 14) / 2,
            (w - 16).max(20),
            if value.is_empty() { placeholder } else { value },
            12,
            false,
            if value.is_empty() { MUTED } else { WHITE },
        );
    }

    fn draw_capture_workspace(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let mode = if self.edit.queen {
            3
        } else if self.edit.remote {
            2
        } else {
            self.edit.detail as usize
        };
        let left = 18;
        let full_w = w - left * 2;

        // Clean workspace sub-toolbar (mode switcher lives in the unified top bar).
        let bar_y = 54;
        c.txt(left, bar_y + 4, 140, "Basic Capture", 16, true, WHITE);
        c.txt(
            left + 132,
            bar_y + 7,
            (full_w - 332).max(160),
            self.mode_hint(),
            12,
            false,
            SOFT,
        );
        self.btn(c, w - left - 186, bar_y + 2, 102, 26, "apply", if active > 0 { "Job running" } else { design::APPLY }, 1);
        self.btn(c, w - left - 78, bar_y + 2, 78, 26, "reset", "Reset", 0);

        // Top row: Capture source & target (left) + Recording Settings Standard MP4 (right).
        let top = 88;
        let top_h = 224;
        let gap = 10;
        let lw = ((full_w - gap) * 55) / 100;
        let rx = left + lw + gap;
        let rw = full_w - lw - gap;

        let body_y = c.dock_pane(
            left,
            top,
            lw,
            top_h,
            "CAPTURE SOURCE & TARGET",
            if self.capture.is_some() { "RECORDING" } else { "STANDBY" },
            if self.capture.is_some() { RED } else { GREEN },
        );
        let ix = left + 12;
        let iw = lw - 24;
        let src_pages = self.cap_sources.len().div_ceil(4).max(1);
        self.cap_src_page = self.cap_src_page.min(src_pages - 1);
        c.txt(ix, body_y + 7, 160, "Detected sources", 12, true, SOFT);
        if src_pages > 1 {
            self.btn(c, left + lw - 190, body_y + 4, 26, 24, "cap_src_prev", "<", 0);
            c.center(
                left + lw - 162,
                body_y + 4,
                38,
                24,
                &format!("{}/{}", self.cap_src_page + 1, src_pages),
                11,
                false,
                SOFT,
            );
            self.btn(c, left + lw - 122, body_y + 4, 26, 24, "cap_src_next", ">", 0);
        }
        self.btn(c, left + lw - 90, body_y + 4, 78, 24, "capture_refresh", "Refresh", 0);

        let page_start = self.cap_src_page * 4;
        let page_end = (page_start + 4).min(self.cap_sources.len());
        let src_bw = (iw - 8) / 2;
        for (slot, i) in (page_start..page_end).enumerate() {
            let src = &self.cap_sources[i];
            let label: String = src.label.chars().take(30).collect();
            let col = (slot % 2) as i32;
            let row = (slot / 2) as i32;
            self.btn(
                c,
                ix + col * (src_bw + 8),
                body_y + 32 + row * 28,
                src_bw,
                24,
                &format!("cap_src:{i}"),
                &label,
                if i == self.cap_idx { 2 } else { 0 },
            );
        }
        if self.cap_sources.is_empty() {
            c.txt(ix, body_y + 40, iw, "No capture sources found. Press Refresh.", 12, false, MUTED);
        }

        c.txt(ix, body_y + 95, 64, "Capture", 12, true, SOFT);
        let engine_modes = crate::capture::CaptureMode::all();
        let mode_track_x = ix + 68;
        let mode_track_w = iw - 68;
        c.seg_track(mode_track_x, body_y + 90, mode_track_w, 26);
        let mc = engine_modes.len().max(1) as i32;
        for (i, engine_mode) in engine_modes.into_iter().enumerate() {
            let sx = mode_track_x + (i as i32 * mode_track_w) / mc;
            let nx = mode_track_x + ((i as i32 + 1) * mode_track_w) / mc;
            self.seg_btn(
                c,
                sx,
                body_y + 90,
                nx - sx,
                26,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                self.cap_mode == engine_mode,
                i == 0,
            );
        }

        c.txt(ix, body_y + 126, 64, "Title", 12, true, SOFT);
        let title = self.cap_title.clone();
        let lib_w = 166;
        let title_w = (iw - 68 - lib_w - 8).max(120);
        self.cap_field(c, ix + 68, body_y + 121, title_w, 26, "capedit:", &title, "Stream Capture");
        self.seg_row(
            c,
            ix + iw - lib_w,
            body_y + 121,
            lib_w,
            26,
            &[
                ("cap_cat:movie", "Movies", !self.cap_is_tv),
                ("cap_cat:tv", "TV Shows", self.cap_is_tv),
            ],
        );

        let status_line = if let Some(ref cap) = self.capture {
            let secs = cap.elapsed().as_secs();
            let frames = cap.frames();
            format!("Recording {:02}:{:02}  ({frames} frames)", secs / 60, secs % 60)
        } else {
            let target_dir = self.capture_output_dir();
            format!("Folder: {}", target_dir.display())
        };
        c.txt(ix, body_y + 162, (iw - 178).max(100), &status_line, 11, false, SOFT);
        self.btn(
            c,
            ix + iw - 168,
            body_y + 156,
            168,
            28,
            "capture_toggle",
            if self.capture.is_some() { "Stop capture" } else { "Start capture" },
            if self.capture.is_some() { 4 } else { 1 },
        );

        // Right top pane: Recording Settings (Standard MP4 default, zero text overlap).
        let rbody_y = c.dock_pane(
            rx,
            top,
            rw,
            top_h,
            "RECORDING SETTINGS · BASIC MODE",
            "STANDARD MP4",
            CYAN,
        );
        let rix = rx + 12;
        let riw = rw - 24;
        let mut cap_settings = crate::screen_capture::config::EngineSettings::load();
        crate::screen_capture::settings::promote_extra(&mut cap_settings, &self.edit.extra);
        let rc_sel = cap_settings.basic.rate_control.trim().to_lowercase();
        let codec_sel = cap_settings.basic.video_codec.trim().to_lowercase();
        let timing_sel = cap_settings.basic.timing.trim().to_lowercase();

        // Row 1: Bitrate, FPS, Timing, Container
        c.txt(rix, rbody_y + 6, 108, "Bitrate (kbps)", 11, true, SOFT);
        c.txt(rix + 116, rbody_y + 6, 70, "FPS", 11, true, SOFT);
        c.txt(rix + 194, rbody_y + 6, 128, "Timing", 11, true, SOFT);
        c.txt(rix + 332, rbody_y + 6, 120, "Container", 11, true, SOFT);
        let bitrate = self.edit.extra.capture_video_bitrate_kbps.clone();
        self.cap_field(c, rix, rbody_y + 22, 108, 26, "capedit:bitrate", &bitrate, "8000");
        let fps = self.edit.extra.capture_fps.clone();
        self.cap_field(c, rix + 116, rbody_y + 22, 70, 26, "capedit:fps", &fps, "30");
        self.seg_row(
            c,
            rix + 194,
            rbody_y + 22,
            128,
            26,
            &[
                ("captiming:cfr", "CFR", timing_sel == "cfr"),
                ("captiming:vfr", "VFR", timing_sel == "vfr"),
            ],
        );
        self.btn(c, rix + 332, rbody_y + 22, (riw - 332).max(66), 26, "capcontainer:mp4", "MP4", 2);

        // Row 2: Rate control + Codec (unified segmented tracks)
        let r2 = rbody_y + 56;
        let rc_w = (riw * 56) / 100;
        let cd_x = rix + rc_w + 10;
        let cd_w = riw - rc_w - 10;
        c.txt(rix, r2, rc_w, "Rate control", 11, true, SOFT);
        c.txt(cd_x, r2, cd_w, "Codec", 11, true, SOFT);
        self.seg_row(
            c,
            rix,
            r2 + 16,
            rc_w,
            26,
            &[
                ("caprc:cbr", "CBR", rc_sel == "cbr"),
                ("caprc:vbr", "VBR", rc_sel == "vbr"),
                ("caprc:cqp", "CQP", rc_sel == "cqp"),
                ("caprc:lossless", "Lossless", rc_sel == "lossless"),
            ],
        );
        self.seg_row(
            c,
            cd_x,
            r2 + 16,
            cd_w,
            26,
            &[
                ("capcodec:h264", "H.264", codec_sel == "h264"),
                ("capcodec:hevc", "HEVC", codec_sel == "hevc"),
                ("capcodec:av1", "AV1", codec_sel == "av1"),
            ],
        );

        // Row 3: Audio tracks + Quick Pro Workspace hint
        let r3 = rbody_y + 106;
        c.txt(rix, r3, riw, "Audio tracks", 11, true, SOFT);
        let tracks = self.edit.extra.capture_audio_tracks.clone();
        self.cap_field(c, rix, r3 + 16, riw, 26, "capedit:audio_tracks", &tracks, "aac:48000:2:16:192");
        c.txt(
            rix,
            r3 + 50,
            riw,
            "Hands-free MP4 capture. Switch to Professional in the top bar for multi-pane studio controls.",
            11,
            false,
            MUTED,
        );

        // Middle row: Capture Studio + Macro Pad dock panes.
        let strip_y = h - 178;
        let ws_y = top + top_h + 8;
        let ws_h = (strip_y - ws_y - 8).max(206);
        let cs_w = ((full_w - gap) * 53) / 100;
        let pad_x = left + cs_w + gap;
        let pad_w = full_w - cs_w - gap;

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

        let cs_badge = if cs_recording {
            "REC"
        } else if cs_streaming {
            "STREAM"
        } else {
            cs_mode.label()
        };
        let cs_body = c.dock_pane(
            left,
            ws_y,
            cs_w,
            ws_h,
            "CAPTURE STUDIO",
            cs_badge,
            if cs_recording || cs_streaming { RED } else { SOFT },
        );
        let cs_ix = left + 12;
        let cs_iw = cs_w - 24;

        // Source row
        self.btn(c, cs_ix, cs_body + 6, 26, 24, "cs_src_prev", "<", 0);
        self.btn(c, cs_ix + 30, cs_body + 6, 26, 24, "cs_src_next", ">", 0);
        self.btn(c, cs_ix + 60, cs_body + 6, 68, 24, "cs_rescan", "Rescan", 0);
        let mode_w = 112;
        let mode_x = cs_ix + cs_iw - mode_w;
        self.btn(
            c,
            mode_x,
            cs_body + 6,
            mode_w,
            24,
            "cs_mode",
            cs_mode.label(),
            if cs_mode == crate::dazzle_capture_studio_widgets::ProductMode::Professional { 2 } else { 0 },
        );
        c.txt(
            cs_ix + 136,
            cs_body + 10,
            (mode_x - (cs_ix + 142)).max(60),
            &format!("{cs_sel_name} · {cs_count} sources"),
            12,
            false,
            SOFT,
        );

        // Rate / Bitrate / CFR / Multi-audio row
        let fy = cs_body + 38;
        let mut fx = cs_ix;
        for field in crate::dazzle_capture_studio_widgets::CAPTURE_STUDIO_FIELDS.iter().copied() {
            let buf: String = match field {
                "frame_rate" => self.cs_frame_rate_buf.clone(),
                "bitrate" => self.cs_bitrate_buf.clone(),
                _ => String::new(),
            };
            let (placeholder, fw) = match field {
                "frame_rate" => ("30 fps", 64),
                "bitrate" => ("8000 kbps", 82),
                _ => ("", 64),
            };
            self.cap_field(c, fx, fy, fw, 26, &format!("capedit:cs_{field}"), &buf, placeholder);
            fx += fw + 6;
        }
        self.btn(c, fx, fy, 48, 26, "cs_cfr", "CFR", if cs_cfr { 2 } else { 0 });
        self.btn(c, fx + 54, fy, 88, 26, "cs_multi", "Multi audio", if cs_multi { 2 } else { 0 });

        // Codec & Transition segmented tracks
        let ey = cs_body + 72;
        self.seg_row(
            c,
            cs_ix,
            ey,
            192,
            26,
            &[
                ("cs_codec:h264", "H.264", cs_codec == crate::dazzle_capture_studio_widgets::VideoCodec::H264),
                ("cs_codec:hevc", "HEVC", cs_codec == crate::dazzle_capture_studio_widgets::VideoCodec::Hevc),
                ("cs_codec:av1", "AV1", cs_codec == crate::dazzle_capture_studio_widgets::VideoCodec::Av1),
            ],
        );
        self.seg_row(
            c,
            cs_ix + 202,
            ey,
            (cs_iw - 202).max(220),
            26,
            &[
                ("cs_transition:cut", "Cut", cs_transition == crate::dazzle_capture_studio_widgets::SceneTransition::Cut),
                ("cs_transition:fade", "Fade", cs_transition == crate::dazzle_capture_studio_widgets::SceneTransition::Fade),
                ("cs_transition:swipe", "Swipe", cs_transition == crate::dazzle_capture_studio_widgets::SceneTransition::Swipe),
                ("cs_transition:luma_wipe", "Luma wipe", cs_transition == crate::dazzle_capture_studio_widgets::SceneTransition::LumaWipe),
            ],
        );

        // Transport row
        let ty = cs_body + 106;
        let tbw = (cs_iw - 16) / 3;
        self.btn(
            c,
            cs_ix,
            ty,
            tbw,
            28,
            "cs_record",
            if cs_recording { "Stop recording" } else { "Record" },
            if cs_recording { 4 } else { 1 },
        );
        self.btn(
            c,
            cs_ix + tbw + 8,
            ty,
            tbw,
            28,
            "cs_stream",
            if cs_streaming { "Stop stream" } else { "Stream" },
            if cs_streaming { 4 } else { 0 },
        );
        self.btn(c, cs_ix + (tbw + 8) * 2, ty, tbw, 28, "cs_clip", "Save clip", 0);

        let cs_clip_note = match &cs_last_clip {
            Some(receipt) => format!("last clip {} s ({} pkts)", receipt.requested_seconds, receipt.packet_count),
            None => "no clip saved".to_string(),
        };
        c.txt(
            cs_ix,
            ws_y + ws_h - 20,
            cs_iw,
            &format!(
                "{} · {} fps · {} kbps · {} s replay · {} tracks · {}",
                cs_codec.label().to_uppercase(),
                cs_frame_rate,
                cs_bitrate,
                cs_retention,
                cs_track_count,
                cs_clip_note
            ),
            11,
            false,
            MUTED,
        );

        // Right middle pane: Macro Pad.
        self.draw_macro_pad_pane(c, pad_x, ws_y, pad_w, ws_h);

        // Bottom shared pipeline strip: Automation, AI assistance, Upscaling.
        let strip_h = (h - 34 - strip_y).max(134);
        let gw = (full_w - gap * 2) / 3;
        let x1 = left;
        let x2 = left + gw + gap;
        let x3 = left + (gw + gap) * 2;
        let gw3 = full_w - (gw + gap) * 2;

        let b1 = c.dock_pane(x1, strip_y, gw, strip_h, "AUTOMATION", "", SOFT);
        let iw1 = gw - 24;
        self.toggle(c, x1 + 12, b1 + 6, iw1, "capautorec", "Start recording automatically", self.edit.extra.capture_auto_record);
        self.toggle(c, x1 + 12, b1 + 38, iw1, "auto", design::AUTO_START_ON_INSERT, self.edit.auto);
        self.toggle(
            c,
            x1 + 12,
            b1 + 70,
            iw1,
            "eject",
            if self.edit.queen { "Eject after saving" } else { design::EJECT_AFTER_READING },
            self.edit.eject,
        );

        let b2 = c.dock_pane(x2, strip_y, gw, strip_h, "AI ASSISTANCE", if self.edit.extra.ai_assist { "ON" } else { "LOCAL ONLY" }, if self.edit.extra.ai_assist { CYAN } else { SOFT });
        let iw2 = gw - 24;
        self.toggle(c, x2 + 12, b2 + 6, iw2, "aifx", "Enable AI assistance", self.edit.extra.ai_assist);
        c.txt(x2 + 12, b2 + 38, iw2, "Everything runs locally when AI is off.", 11, false, MUTED);
        self.seg_row(
            c,
            x2 + 12,
            b2 + 56,
            iw2,
            26,
            &[
                ("mode0", "Standard", mode == 0),
                ("mode1", "Adaptive", mode == 1),
                ("mode2", "AI worker", mode == 2),
                ("mode3", "AI DVD", mode == 3),
            ],
        );
        c.txt(
            x2 + 12,
            b2 + 88,
            iw2,
            [
                "Resize without extra sharpening.",
                "Learn a detail filter from the current film.",
                "Uses your selected worker in Connections.",
                "DVD Play / configured AI",
            ][mode],
            11,
            false,
            SOFT,
        );

        let b3 = c.dock_pane(x3, strip_y, gw3, strip_h, "UPSCALING PIPELINE", "", SOFT);
        let iw3 = gw3 - 24;
        self.seg_row(
            c,
            x3 + 12,
            b3 + 12,
            iw3,
            28,
            &[
                ("size0", "Source", self.edit.height == 0),
                ("size1080", "1080p", self.edit.height == 1080),
                ("size2160", "4K", self.edit.height == 2160),
            ],
        );
        self.toggle(c, x3 + 12, b3 + 50, iw3, "hw", "Prefer hardware encoding", self.edit.hw);
        c.txt(
            x3 + 12,
            b3 + 86,
            iw3,
            "Applies across capture, disc intake and render queue.",
            11,
            false,
            MUTED,
        );
    }

    /// Reusable Macro Pad dock pane (used in both Basic Capture and Professional Mode Macros layout).
    fn draw_macro_pad_pane(&mut self, c: &mut Canvas, pad_x: i32, ws_y: i32, pad_w: i32, ws_h: i32) {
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

        let body_y = c.dock_pane(
            pad_x,
            ws_y,
            pad_w,
            ws_h,
            &format!("MACRO PAD · {}×{}", pad_grid.0, pad_grid.1),
            &format!("{pad_on_air} ON AIR"),
            if pad_on_air > 0 { RED } else { SOFT },
        );
        let inner_x = pad_x + 10;
        let inner_w = (pad_w - 20).max(200);

        // Top control row: grid page + mode toggle (never truncated).
        let mode_w = 104;
        let mode_x = inner_x + inner_w - mode_w;
        self.btn(
            c,
            mode_x,
            body_y + 4,
            mode_w,
            24,
            "pad_mode",
            pad_mode.label(),
            if pad_mode == crate::dazzle_capture_studio_widgets::ProductMode::Professional { 2 } else { 0 },
        );

        let ctrl_block_h = 84;
        let grid_top = body_y + 32;
        let grid_avail_h = (ws_y + ws_h - 6 - ctrl_block_h - grid_top).max(26);
        let key_gap = 4;
        let key_h = 24;
        let visible_rows = ((grid_avail_h + key_gap) / (key_h + key_gap)).max(1) as usize;
        let max_cols_fit = ((inner_w + key_gap) / (58 + key_gap)).max(1) as usize;
        let visible_cols = pad_grid.1.max(1).min(max_cols_fit);
        let per_page = (visible_rows * visible_cols).max(1);
        let key_pages = pad_keys.len().div_ceil(per_page).max(1);
        self.pad_key_page = self.pad_key_page.min(key_pages - 1);

        if key_pages > 1 {
            self.btn(c, inner_x, body_y + 4, 24, 24, "pad_page_prev", "<", 0);
            c.center(
                inner_x + 26,
                body_y + 4,
                40,
                24,
                &format!("{}/{}", self.pad_key_page + 1, key_pages),
                11,
                false,
                SOFT,
            );
            self.btn(c, inner_x + 68, body_y + 4, 24, 24, "pad_page_next", ">", 0);
        } else {
            c.txt(inner_x, body_y + 9, (mode_x - inner_x - 8).max(60), "Press any key to execute or select", 11, false, MUTED);
        }

        let key_w = ((inner_w - (visible_cols as i32 - 1) * key_gap) / visible_cols as i32).max(24);
        let key_start = self.pad_key_page * per_page;
        for (slot, key) in pad_keys.iter().skip(key_start).take(per_page).enumerate() {
            let row = slot / visible_cols;
            let col = slot % visible_cols;
            let kx = inner_x + col as i32 * (key_w + key_gap);
            let ky = grid_top + row as i32 * (key_h + key_gap);
            let tally = self
                .stream_deck
                .tally(key.index)
                .unwrap_or(crate::dazzle_capture_studio_widgets::TallyState::Off);
            let hot = self.hit(c, kx, ky, key_w, key_h, &format!("pad_key:{}", key.index));
            let selected = key.index == pad_selected_key;
            let bg = match tally {
                crate::dazzle_capture_studio_widgets::TallyState::OnAir => 0x5c1f28,
                crate::dazzle_capture_studio_widgets::TallyState::Preview => 0x523b1c,
                crate::dazzle_capture_studio_widgets::TallyState::Off => FIELD,
            };
            let border = if hot {
                CYAN
            } else if selected {
                AMBER
            } else {
                LINE
            };
            c.panel(kx, ky, key_w, key_h, 4, if hot { mix(bg, WHITE, 0.12) } else { bg }, border);
            c.center(kx + 3, ky, key_w - 6, key_h, &key.label, 11, selected, WHITE);
        }

        // Row A: Key assignment
        let ctrl_y = ws_y + ws_h - ctrl_block_h - 4;
        let assign_w = 64;
        let assign_x = inner_x + inner_w - assign_w;
        self.btn(c, inner_x, ctrl_y, 24, 24, "pad_sel_prev", "<", 0);
        c.center(inner_x + 26, ctrl_y, 30, 24, &format!("K{}", pad_selected_key + 1), 11, true, WHITE);
        self.btn(c, inner_x + 58, ctrl_y, 24, 24, "pad_sel_next", ">", 0);
        let cmd_x = inner_x + 88;
        self.btn(c, cmd_x, ctrl_y, 24, 24, "pad_cmd_prev", "<", 0);
        let cmd_next_x = assign_x - 30;
        c.center(cmd_x + 26, ctrl_y, (cmd_next_x - (cmd_x + 28)).max(40), 24, selected_cmd, 11, false, SOFT);
        self.btn(c, cmd_next_x, ctrl_y, 24, 24, "pad_cmd_next", ">", 0);
        self.btn(c, assign_x, ctrl_y, assign_w, 24, "pad_assign", "Assign", 2);

        // Row B: Playbook selector + Run playbook
        let pb_y = ctrl_y + 28;
        let run_pb_w = 104;
        let run_pb_x = inner_x + inner_w - run_pb_w;
        c.txt(inner_x, pb_y + 5, 56, "Playbook", 11, true, SOFT);
        let pb_prev_x = inner_x + 60;
        let pb_next_x = run_pb_x - 30;
        self.btn(c, pb_prev_x, pb_y, 24, 24, "pad_pb_prev", "<", 0);
        c.center(pb_prev_x + 26, pb_y, (pb_next_x - (pb_prev_x + 28)).max(40), 24, &pad_selected_pb, 11, false, WHITE);
        self.btn(c, pb_next_x, pb_y, 24, 24, "pad_pb_next", ">", 0);
        self.btn(c, run_pb_x, pb_y, run_pb_w, 24, "pad_run_playbook", "Run playbook", 0);

        // Row C: Clip window + Instant clip
        let clip_y = ctrl_y + 56;
        c.txt(inner_x, clip_y + 5, 34, "Clip", 11, true, SOFT);
        self.btn(c, inner_x + 36, clip_y, 24, 24, "pad_clip_less", "-", 0);
        self.cap_field(c, inner_x + 64, clip_y, 58, 24, "capedit:pad_clip_window", &pad_clip_buf, "60");
        self.btn(c, inner_x + 126, clip_y, 24, 24, "pad_clip_more", "+", 0);
        self.btn(c, inner_x + 156, clip_y, 96, 24, "pad_instant_clip", "Instant clip", 1);
        let pad_clip_note = match self.stream_deck.last_clip() {
            Some(receipt) => format!("Saved {} s ({} pkts)", receipt.requested_seconds, receipt.packet_count),
            None => "Replay ring ready".to_owned(),
        };
        c.txt(inner_x + 260, clip_y + 5, (inner_x + inner_w - (inner_x + 260)).max(40), &pad_clip_note, 11, false, SOFT);
    }
}
