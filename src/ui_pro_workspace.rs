// The Professional Mode Multi-Pane Broadcast & Studio Workspace.
// Switching to Professional Mode switches the entire window into a real multi-pane
// workstation: Dual Program/Preview canvas stage, Scenes, Sources & Layers, Audio Mixer
// with live broadcast PPM level meters, Scene Transitions, Broadcast/NLE Output & Controls,
// Signal Scopes, Macro Pad & Playbook dock, and customizable dock layouts.
// Included inside ui.rs; shares the unified pro studio design language.
impl App {
    fn pro_layout_name(&self) -> String {
        self.studio_settings
            .get_text("pro.layout")
            .unwrap_or_else(|_| "broadcast".to_owned())
    }

    /// The folder the dock reads saved scene collections from. It follows
    /// `scene_collections.directory` from the current settings snapshot and
    /// falls back to the data folder's `scene-collections`.
    fn pro_collections_directory(&self) -> PathBuf {
        crate::engine_cli::configured_scene_collections_dir(&self.studio_settings)
    }

    /// Refresh the cached list of saved scene collections. The list is
    /// scanned from the folder the settings snapshot names and is reused for
    /// two seconds, so the dock label and the switch button always read the
    /// same list.
    fn pro_collections_refresh(&mut self) {
        let collection_dir = self.pro_collections_directory();
        let needs_refresh = self.pro_collections_dir.as_ref() != Some(&collection_dir)
            || self
                .pro_collections_synced
                .is_none_or(|synced| synced.elapsed() >= Duration::from_secs(2));
        if !needs_refresh {
            return;
        }
        self.pro_collections_cache = crate::scene_collections::list(&collection_dir)
            .unwrap_or_default()
            .into_iter()
            .map(|collection| collection.name)
            .collect();
        self.pro_collections_dir = Some(collection_dir);
        self.pro_collections_synced = Some(Instant::now());
    }

    /// The collection the dock shows as active: the active setting when that
    /// collection is still saved, otherwise the first saved collection.
    fn pro_active_collection(&self) -> Option<String> {
        let active = self
            .studio_settings
            .get_text("scene_collections.active_collection")
            .unwrap_or_default();
        self.pro_collections_cache
            .iter()
            .find(|name| **name == active)
            .cloned()
            .or_else(|| self.pro_collections_cache.first().cloned())
    }

    fn pro_studio_mode_enabled(&self) -> bool {
        self.studio_settings
            .get_bool("studio.studio_mode")
            .unwrap_or(true)
    }

    fn draw_pro_studio_workspace(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let active_jobs = self.jobs.iter().filter(|j| j.active()).count();
        let left = 12;
        let full_w = w - left * 2;
        let layout = self.pro_layout_name();
        let studio_mode = self.pro_studio_mode_enabled();
        let recording = self.has_active_capture();
        let streaming = self.mcp.studio_streaming() || self.capture_studio.streaming();
        let vcam = self
            .studio_settings
            .get_bool("output.virtual_camera_enabled")
            .unwrap_or(false);
        let replay_armed = self
            .studio_settings
            .get_bool("output.replay_buffer_enabled")
            .unwrap_or(true);
        let container = self
            .studio_settings
            .get_text("output.container")
            .unwrap_or_else(|_| "hybrid_mp4".into());
        let color_space = self
            .studio_settings
            .get_text("video.color_space")
            .unwrap_or_else(|_| "rec709".into());
        let nle_timing = self
            .studio_settings
            .get_text("nle.frame_timing")
            .unwrap_or_else(|_| "cfr".into());
        let tc_source = self
            .studio_settings
            .get_text("nle.timecode_source")
            .unwrap_or_else(|_| "record_run".into());
        let tc_start = match tc_source.as_str() {
            "zero_start" => "00:00:00:00".to_owned(),
            "free_run" => {
                let sec_of_day = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| (d.as_secs() % 86_400) as u32)
                    .unwrap_or(0);
                format!(
                    "{:02}:{:02}:{:02}:00",
                    sec_of_day / 3_600,
                    (sec_of_day % 3_600) / 60,
                    sec_of_day % 60
                )
            }
            _ => self
                .studio_settings
                .get_text("nle.timecode_start")
                .unwrap_or_else(|_| "01:00:00:00".into()),
        };

        // Pro Studio Workspace Toolbar (y = 50..80): dock layout presets, Studio Mode,
        // Capture Engine Mode, live profile summary, Apply & Reset.
        let bar_y = 50;
        c.fill_rect(0, bar_y, w, 30, mix(CHROME, PANEL, 0.55));
        c.fill_rect(0, bar_y + 30, w, 1, LINE);
        self.seg_row(
            c,
            left,
            bar_y + 3,
            340,
            24,
            &[
                ("pro:layout:broadcast", "Broadcast", layout == "broadcast"),
                ("pro:layout:edit_color", "Edit & Color", layout == "edit_color"),
                ("pro:layout:macros", "Macro Pad", layout == "macros"),
                ("pro:layout:compact", "Compact", layout == "compact"),
            ],
        );
        self.seg_row(
            c,
            left + 348,
            bar_y + 3,
            192,
            24,
            &[
                ("cap_mode:studio", "Studio", self.cap_mode == crate::capture::CaptureMode::Studio),
                ("cap_mode:window", "Window", self.cap_mode == crate::capture::CaptureMode::Window),
                ("cap_mode:automatic", "Auto", self.cap_mode == crate::capture::CaptureMode::Automatic),
            ],
        );
        self.btn(
            c,
            left + 548,
            bar_y + 3,
            104,
            24,
            "pro:studio_mode",
            if studio_mode { "Dual View" } else { "Single View" },
            if studio_mode { 2 } else { 0 },
        );
        self.btn(
            c,
            left + 658,
            bar_y + 3,
            72,
            24,
            "cap_radio_open",
            "Radio",
            0,
        );
        let badge_x = left + 738;
        let right_btns_x = w - left - 252;
        if right_btns_x > badge_x + 90 {
            let summary = format!(
                "{} · {} · {}",
                container.replace('_', " ").to_uppercase(),
                nle_timing.to_uppercase(),
                color_space.replace('_', " ").to_uppercase()
            );
            c.txt(badge_x, bar_y + 8, right_btns_x - badge_x - 8, &summary, 11, true, CYAN);
        }
        self.btn(c, right_btns_x, bar_y + 3, 76, 24, "pro:export", "Export", 0);
        self.btn(
            c,
            right_btns_x + 82,
            bar_y + 3,
            92,
            24,
            "apply",
            if active_jobs > 0 { "Locked" } else { design::APPLY },
            1,
        );
        self.btn(c, right_btns_x + 180, bar_y + 3, 72, 24, "reset", "Reset", 0);

        // Live snapshots from the real Studio engine.
        let (scenes, active_scene_idx, layers) =
            self.mcp.studio_scenes_snapshot().unwrap_or_else(|error| {
                self.status = error;
                self.pro_scene_frame_cache.clear();
                self.pro_gui_transition = None;
                Default::default()
            });
        let (track_count, audio_tracks) = self.mcp.studio_audio_snapshot();
        self.pro_solo_tracks = self.mcp.studio_solo_tracks_snapshot().into_iter().collect();
        let (track_levels, scope_luma, scope_chroma, scope_audio, live_program_frame, _vcam_live_status, loudness_meters) =
            self.mcp.studio_live_telemetry();
        if let Some(index) = self.mcp.preview_index().filter(|&i| i < scenes.len()) {
            self.pro_preview_scene = index;
        } else if self.pro_preview_scene >= scenes.len() {
            self.pro_preview_scene = active_scene_idx.min(scenes.len().saturating_sub(1));
        }
        let program_scene = scenes
            .get(active_scene_idx)
            .cloned()
            .unwrap_or_else(|| ("Scene unavailable".into(), 1920, 1080, 0));
        let preview_scene = scenes
            .get(self.pro_preview_scene)
            .cloned()
            .unwrap_or_else(|| program_scene.clone());

        self.draw_automation(c, left, 85, full_w, 6);
        let body_top = 118;
        let body_bottom = h - 32;
        let gap = 8;

        // ===================================================================
        // UPPER STAGE: Dual Program / Preview Canvas + Signal & Studio Inspector
        // ===================================================================
        let stage_h = if layout == "compact" { 174 } else { 200 };
        let inspector_w = 336;
        let monitors_w = full_w - inspector_w - gap;

        if studio_mode {
            let mon_w = (monitors_w - gap) / 2;
            // Preview Monitor (Amber tally)
            self.draw_studio_monitor(
                c,
                left,
                body_top,
                mon_w,
                stage_h,
                false,
                self.pro_preview_scene,
                &preview_scene.0,
                preview_scene.1,
                preview_scene.2,
                preview_scene.3,
                &layers,
                false,
                false,
                &tc_start,
                None,
            );
            // Program Monitor (On-Air Crimson / Ready Emerald tally)
            self.draw_studio_monitor(
                c,
                left + mon_w + gap,
                body_top,
                monitors_w - mon_w - gap,
                stage_h,
                true,
                active_scene_idx,
                &program_scene.0,
                program_scene.1,
                program_scene.2,
                program_scene.3,
                &layers,
                recording,
                streaming,
                &tc_start,
                live_program_frame.as_ref(),
            );
        } else {
            self.draw_studio_monitor(
                c,
                left,
                body_top,
                monitors_w,
                stage_h,
                true,
                active_scene_idx,
                &program_scene.0,
                program_scene.1,
                program_scene.2,
                program_scene.3,
                &layers,
                recording,
                streaming,
                &tc_start,
                live_program_frame.as_ref(),
            );
        }

        // Right Stage Pane: Live Signal Scope + Studio Stream / Card / FX / Tune Inspector
        let insp_x = left + monitors_w + gap;
        let ib = c.dock_pane(
            insp_x,
            body_top,
            inspector_w,
            stage_h,
            "SIGNAL SCOPE & STUDIO I/O",
            if streaming { "LIVE" } else if recording { "REC" } else { "READY" },
            if streaming || recording { RED } else { CYAN },
        );
        let iix = insp_x + 10;
        let iiw = inspector_w - 20;

        // Live calibrated IRE waveform / audio scope driven strictly by real measured frame/audio data (0.0 when idle)
        let scope_h = if layout == "compact" { 34 } else { 44 };
        c.signal_scope(
            iix,
            ib + 4,
            iiw,
            scope_h,
            &scope_luma,
            &scope_chroma,
            &scope_audio,
            recording || streaming,
        );
        let f_y = ib + scope_h + 8;
        let half = (iiw - 6) / 2;
        c.txt(iix, f_y, half, "Stream output", 11, true, SOFT);
        c.txt(iix + half + 6, f_y, half, "Capture card / SDI", 11, true, SOFT);
        let stream_val = self.edit.extra.capture_stream.clone();
        self.cap_field(c, iix, f_y + 14, half, 24, "capedit:stream", &stream_val, "rtmps://, srt://, or rist://");
        let card_val = self.edit.extra.capture_card.clone();
        self.cap_field(c, iix + half + 6, f_y + 14, half, 24, "capedit:card", &card_val, "Any input device");

        let fx_y = f_y + 42;
        self.btn(
            c,
            iix,
            fx_y,
            half,
            24,
            "cap_camfx",
            if self.edit.extra.capture_camera_fx { "Cam FX: On" } else { "Cam FX: Off" },
            if self.edit.extra.capture_camera_fx { 2 } else { 0 },
        );
        self.btn(
            c,
            iix + half + 6,
            fx_y,
            half,
            24,
            "cap_micfx",
            if self.edit.extra.capture_mic_fx { "Mic FX: On" } else { "Mic FX: Off" },
            if self.edit.extra.capture_mic_fx { 2 } else { 0 },
        );

        let tune_y = fx_y + 28;
        let tune_sel = match self.edit.extra.capture_encoder_tune.as_str() {
            "speed" => 1,
            "quality" => 2,
            "low_latency" => 3,
            _ => 0,
        };
        self.seg_row(
            c,
            iix,
            tune_y,
            iiw,
            24,
            &[
                ("tune0", "Auto", tune_sel == 0),
                ("tune1", "Speed", tune_sel == 1),
                ("tune2", "Quality", tune_sel == 2),
                ("tune3", "Low lat", tune_sel == 3),
            ],
        );

        let auto_y = tune_y + 28;
        self.btn(
            c,
            iix,
            auto_y,
            half,
            24,
            "capautorec",
            "Record on stream",
            if self.studio_settings.get_bool("studio.auto_record_when_streaming").unwrap_or(false) { 2 } else { 0 },
        );
        self.btn(
            c,
            iix + half + 6,
            auto_y,
            half,
            24,
            "aifx",
            if self.edit.extra.ai_assist { "AI Assist: On" } else { "AI Assist: Off" },
            if self.edit.extra.ai_assist { 2 } else { 0 },
        );

        // ===================================================================
        // MIDDLE & LOWER DOCK DECK (changes cleanly per selected Pro Layout!)
        // ===================================================================
        let dock_y = body_top + stage_h + gap;
        let dock_total_h = (body_bottom - dock_y).max(240);

        if layout == "macros" {
            // Expanded Macro Pad + Capture Studio + Quick Audio Mixer layout
            let pad_w = (full_w * 58) / 100;
            let right_w = full_w - pad_w - gap;
            self.draw_macro_pad_pane(c, left, dock_y, pad_w, dock_total_h);
            let mix_h = (dock_total_h - gap) / 2;
            self.draw_pro_audio_mixer_dock(c, left + pad_w + gap, dock_y, right_w, mix_h, track_count, &audio_tracks, &track_levels, &loudness_meters);
            self.draw_pro_controls_dock(
                c,
                left + pad_w + gap,
                dock_y + mix_h + gap,
                right_w,
                dock_total_h - mix_h - gap,
                recording,
                streaming,
                vcam,
                replay_armed,
                &container,
            );
            return;
        }

        if layout == "edit_color" {
            // NLE Interchange, Color Pipeline, Timecode, Proxy & Scopes layout
            let nle_w = (full_w * 58) / 100;
            let right_w = full_w - nle_w - gap;
            self.draw_pro_nle_color_dock(c, left, dock_y, nle_w, dock_total_h);
            let mix_h = (dock_total_h - gap) / 2;
            self.draw_pro_audio_mixer_dock(c, left + nle_w + gap, dock_y, right_w, mix_h, track_count, &audio_tracks, &track_levels, &loudness_meters);
            self.draw_pro_controls_dock(
                c,
                left + nle_w + gap,
                dock_y + mix_h + gap,
                right_w,
                dock_total_h - mix_h - gap,
                recording,
                streaming,
                vcam,
                replay_armed,
                &container,
            );
            return;
        }

        // Default "broadcast" & "compact" multi-pane studio dock grid:
        // Row 1 (docks_h): Scenes | Sources & Layers | Audio Mixer | Transitions & Broadcast Controls
        // Row 2 (bottom_h): Upscaling & Disc Pipeline | Inline Macro Pad & Recording Strip
        let bottom_h = if layout == "compact" { 98 } else { 108 };
        let docks_h = (dock_total_h - bottom_h - gap).max(176);

        let w_scenes = 196;
        let w_sources = 264;
        let w_mixer = 310;
        let w_ctrl = (full_w - w_scenes - w_sources - w_mixer - gap * 3).max(320);

        let x_scenes = left;
        let x_sources = x_scenes + w_scenes + gap;
        let x_mixer = x_sources + w_sources + gap;
        let x_ctrl = x_mixer + w_mixer + gap;

        // Dock 1: SCENES
        self.draw_pro_scenes_dock(c, x_scenes, dock_y, w_scenes, docks_h, &scenes, active_scene_idx);
        // Dock 2: SOURCES & LAYERS
        self.draw_pro_sources_dock(c, x_sources, dock_y, w_sources, docks_h, &layers);
        // Dock 3: AUDIO MIXER (with live broadcast PPM meters)
        self.draw_pro_audio_mixer_dock(c, x_mixer, dock_y, w_mixer, docks_h, track_count, &audio_tracks, &track_levels, &loudness_meters);
        // Dock 4: TRANSITIONS, ENCODE & BROADCAST CONTROLS
        self.draw_pro_controls_dock(
            c,
            x_ctrl,
            dock_y,
            w_ctrl,
            docks_h,
            recording,
            streaming,
            vcam,
            replay_armed,
            &container,
        );

        // Bottom Studio Deck Strip: Enhancement/Upscaling/Disc (left) + Quick Macro/Encode/NLE (right)
        let bot_y = dock_y + docks_h + gap;
        let pipe_w = 500;
        let quick_x = left + pipe_w + gap;
        let quick_w = full_w - pipe_w - gap;

        let vsr_arch = self
            .studio_settings
            .get_text("upscale.vsr_architecture")
            .unwrap_or_else(|_| "auto".into());
        let live_vsr_on = self
            .studio_settings
            .get_bool("upscale.capture_live_vsr")
            .unwrap_or(true);
        let vsr_badge = format!(
            "VSR {} · LIVE {}",
            vsr_arch.replace('_', " ").to_uppercase(),
            if live_vsr_on { "ON" } else { "OFF" }
        );
        let pb = c.dock_pane(left, bot_y, pipe_w, bottom_h, "UPSCALE · RESTORE · DISC PIPELINE", &vsr_badge, CYAN);
        let px = left + 10;
        let piw = pipe_w - 20;
        let mode = if self.edit.queen {
            3
        } else if self.edit.remote {
            2
        } else {
            self.edit.detail as usize
        };
        self.seg_row(
            c,
            px,
            pb + 6,
            210,
            26,
            &[
                ("size0", "Source", self.edit.height == 0),
                ("size1080", "1080p", self.edit.height == 1080),
                ("size2160", "4K", self.edit.height == 2160),
            ],
        );
        self.seg_row(
            c,
            px + 218,
            pb + 6,
            piw - 218,
            26,
            &[
                ("mode0", "Standard", mode == 0),
                ("mode1", "Adaptive", mode == 1),
                ("mode2", "AI worker", mode == 2),
                ("mode3", "AI DVD", mode == 3),
            ],
        );
        let b3w = (piw - 16) / 3;
        self.btn(
            c,
            px,
            pb + 40,
            b3w,
            26,
            "hw",
            if self.edit.hw { "HW Encode: On" } else { "HW Encode: Off" },
            if self.edit.hw { 2 } else { 0 },
        );
        self.btn(
            c,
            px + b3w + 8,
            pb + 40,
            b3w,
            26,
            "auto",
            if self.edit.auto { "Auto Disc: On" } else { "Auto Disc: Off" },
            if self.edit.auto { 2 } else { 0 },
        );
        self.btn(
            c,
            px + (b3w + 8) * 2,
            pb + 40,
            b3w,
            26,
            "eject",
            if self.edit.eject { "Eject: On" } else { "Eject: Off" },
            if self.edit.eject { 2 } else { 0 },
        );

        let qb = c.dock_pane(
            quick_x,
            bot_y,
            quick_w,
            bottom_h,
            "ENCODE · MACRO PAD · PLAYBOOKS",
            &format!("{} fps · {} kbps", self.capture_studio.frame_rate(), self.capture_studio.bitrate_kbps()),
            CYAN,
        );
        let qx = quick_x + 10;
        let qiw = quick_w - 20;
        let cs_codec = self.capture_studio.codec();
        self.seg_row(
            c,
            qx,
            qb + 6,
            162,
            26,
            &[
                ("cs_codec:h264", "H.264", cs_codec == crate::capture_studio_widgets::VideoCodec::H264),
                ("cs_codec:hevc", "HEVC", cs_codec == crate::capture_studio_widgets::VideoCodec::Hevc),
                ("cs_codec:av1", "AV1", cs_codec == crate::capture_studio_widgets::VideoCodec::Av1),
            ],
        );
        let fps_buf = self.cs_frame_rate_buf.clone();
        let br_buf = self.cs_bitrate_buf.clone();
        self.cap_field(c, qx + 168, qb + 6, 56, 26, "capedit:cs_frame_rate", &fps_buf, "60");
        self.cap_field(c, qx + 230, qb + 6, 70, 26, "capedit:cs_bitrate", &br_buf, "8000");
        self.btn(c, qx + 306, qb + 6, 48, 26, "cs_cfr", "CFR", if self.capture_studio.constant_frame_rate() { 2 } else { 0 });
        self.btn(c, qx + 360, qb + 6, 86, 26, "cs_multi", "Multi audio", if self.capture_studio.multi_track_audio() { 2 } else { 0 });
        self.btn(c, qx + qiw - 114, qb + 6, 114, 26, "pro:layout:macros", "Full Macro Pad", 0);

        // Quick 5 macro keys + Instant Clip + Playbook run right in the bottom bar!
        let pad_keys = self.stream_deck.keys().to_vec();
        let quick_keys = 4usize.min(pad_keys.len());
        let qk_w = 88;
        for (slot, key) in pad_keys.iter().take(quick_keys).enumerate() {
            let tally = self
                .stream_deck
                .tally(key.index)
                .unwrap_or(crate::capture_studio_widgets::TallyState::Off);
            let style = match tally {
                crate::capture_studio_widgets::TallyState::OnAir => 4,
                crate::capture_studio_widgets::TallyState::Preview => 2,
                crate::capture_studio_widgets::TallyState::Off => 0,
            };
            self.btn(c, qx + slot as i32 * (qk_w + 6), qb + 40, qk_w, 26, &format!("pad_key:{}", key.index), &key.label, style);
        }
        let after_keys = qx + quick_keys as i32 * (qk_w + 6);
        let rem_w = (qx + qiw - after_keys).max(160);
        let half_rem = (rem_w - 6) / 2;
        self.btn(c, after_keys, qb + 40, half_rem, 26, "pad_run_playbook", "Run playbook", 0);
        self.btn(c, after_keys + half_rem + 6, qb + 40, rem_w - half_rem - 6, 26, "pad_instant_clip", "Instant clip", 1);
    }

    fn cached_or_render_scene_frame(
        &mut self,
        scene_index: usize,
        layer_sig: usize,
    ) -> Option<crate::screen_capture::frame::Frame> {
        let key = (scene_index, layer_sig);
        if crate::private_data_redaction::live().ok()?.enabled {
            self.pro_scene_frame_cache.clear();
        }
        if let Some(frame) = self.pro_scene_frame_cache.get(&key) {
            return Some(frame.clone());
        }
        let rendered = crate::screen_capture::studio::recorder::render_preview_scene_snapshot(
            &crate::screen_capture::config::EngineSettings::default(),
            scene_index,
        )?;
        if self.pro_scene_frame_cache.len() >= 16 {
            self.pro_scene_frame_cache.clear();
        }
        self.pro_scene_frame_cache.insert(key, rendered.clone());
        Some(rendered)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_studio_monitor(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        is_program: bool,
        scene_index: usize,
        scene_name: &str,
        canvas_w: u32,
        canvas_h: u32,
        scene_layer_count: usize,
        layers: &[(String, String, bool)],
        recording: bool,
        streaming: bool,
        tc_start: &str,
        live_program_frame: Option<&crate::screen_capture::frame::Frame>,
    ) {
        let title = if is_program { "PROGRAM" } else { "PREVIEW" };
        let badge = if is_program {
            if streaming {
                "ON AIR"
            } else if recording {
                "RECORDING"
            } else {
                "STANDBY"
            }
        } else {
            "STAGED"
        };
        let badge_col = if is_program {
            if streaming || recording { RED } else { GREEN }
        } else {
            AMBER
        };
        let body_y = c.dock_pane(x, y, w, h, title, badge, badge_col);
        let pad = 8;
        let show_performance = is_program && (recording || streaming);
        let footer_h = if show_performance { 58 } else { 28 };
        let vp_x = x + pad;
        let vp_y = body_y + 4;
        let vp_w = w - pad * 2;
        let vp_h = (h - 25 - footer_h - 8).max(80);

        // Calibrated black 16:9 broadcast viewport with crisp border and safe-area reticles.
        c.fill_rect(vp_x, vp_y, vp_w, vp_h, 0x05070b);
        c.stroke_rect(
            vp_x,
            vp_y,
            vp_w,
            vp_h,
            if is_program && (recording || streaming) { RED } else if is_program { LINE_HI } else { mix(AMBER, LINE, 0.55) },
        );

        let mut presented_picture = false;
        if is_program {
            if crate::private_data_redaction::live().is_ok_and(|p| !p.enabled) {
                presented_picture = self.viewport.present(
                    c,
                    crate::preview_viewport::Rect::new(vp_x + 1, vp_y + 1, vp_w - 2, vp_h - 2),
                ).picture;
            }
            if !presented_picture {
                if let Some(live_frame) = live_program_frame {
                    presented_picture = c.blit_bgra_fit(
                        vp_x + 1,
                        vp_y + 1,
                        vp_w - 2,
                        vp_h - 2,
                        live_frame.width,
                        live_frame.height,
                        &live_frame.bgra,
                    );
                }
            }
            if self.pro_gui_transition.as_ref().is_some_and(|(_, _, effect, start)| {
                start.elapsed().as_millis() >= u128::from(effect.duration_of())
            }) {
                self.pro_gui_transition = None;
            }
            if !presented_picture {
                // Animate real GUI standby transition if one is in flight, else render the active Program scene frame.
                let mut standby_frame = None;
                if let Some((from_idx, to_idx, effect, started)) = self.pro_gui_transition.clone() {
                    let elapsed = started.elapsed().as_millis() as u64;
                    if elapsed < effect.duration_of() {
                        if let (Some(f0), Some(f1)) = (
                            self.cached_or_render_scene_frame(from_idx, scene_layer_count),
                            self.cached_or_render_scene_frame(to_idx, scene_layer_count),
                        ) {
                            match crate::screen_capture::studio::blend_transition_frames(&f0, &f1, &effect, elapsed) {
                                Ok(frame) => standby_frame = Some(frame),
                                Err(error) => self.status = error,
                            }
                        }
                    }
                }
                let frame_to_blit = standby_frame
                    .or_else(|| self.cached_or_render_scene_frame(scene_index, scene_layer_count + layers.iter().filter(|l| l.2).count() * 17));
                if let Some(frame) = frame_to_blit {
                    presented_picture = c.blit_bgra_fit(
                        vp_x + 1,
                        vp_y + 1,
                        vp_w - 2,
                        vp_h - 2,
                        frame.width,
                        frame.height,
                        &frame.bgra,
                    );
                }
            }
        } else {
            // Preview Monitor: always render the real cued Preview scene frame!
            if let Some(preview_frame) = self.cached_or_render_scene_frame(scene_index, scene_layer_count) {
                presented_picture = c.blit_bgra_fit(
                    vp_x + 1,
                    vp_y + 1,
                    vp_w - 2,
                    vp_h - 2,
                    preview_frame.width,
                    preview_frame.height,
                    &preview_frame.bgra,
                );
            }
        }
        if presented_picture {
            // Overlay crisp lower-left scene & canvas tally tag over the live scene picture.
            let tag = format!("{scene_name} · {canvas_w}×{canvas_h}");
            let tag_w = (tag.len() as i32 * 7 + 16).min(vp_w - 12).max(80);
            c.fill_rect(vp_x + 6, vp_y + vp_h - 24, tag_w, 18, 0x0b0f17);
            c.stroke_rect(vp_x + 6, vp_y + vp_h - 24, tag_w, 18, LINE);
            c.txt(vp_x + 12, vp_y + vp_h - 23, tag_w - 10, &tag, 10, true, WHITE);
        } else {
            // Draw crisp calibrated broadcast safe-area guides (action-safe 90%, title-safe 80%)
            let ax = vp_x + vp_w / 20;
            let ay = vp_y + vp_h / 20;
            let aw = vp_w - vp_w / 10;
            let ah = vp_h - vp_h / 10;
            c.stroke_rect(ax, ay, aw, ah, 0x182130);
            let tx = vp_x + vp_w / 10;
            let ty = vp_y + vp_h / 10;
            let tw = vp_w - vp_w / 5;
            let th = vp_h - vp_h / 5;
            c.stroke_rect(tx, ty, tw, th, 0x131b27);
            let cx = vp_x + vp_w / 2;
            let cy = vp_y + vp_h / 2;
            c.fill_rect(cx - 8, cy, 17, 1, 0x263247);
            c.fill_rect(cx, cy - 8, 1, 17, 0x263247);

            c.center(vp_x + 12, cy - 22, vp_w - 24, 20, scene_name, 15, true, WHITE);
            let active_layers = layers.iter().filter(|l| l.2).count();
            let detail = format!(
                "{canvas_w}×{canvas_h}  ·  {} active layer{}",
                active_layers,
                if active_layers == 1 { "" } else { "s" }
            );
            c.center(vp_x + 12, cy + 2, vp_w - 24, 18, &detail, 12, false, SOFT);
        }

        // Monitor footer strip: timecode / transition action
        let fy = y + h - footer_h;
        c.fill_rect(x + 1, fy, w - 2, 1, LINE);
        if is_program {
            if show_performance {
                self.draw_capture_performance(c, x + 10, fy + 27, w - 20);
            }
            let elapsed = if let Some(cap) = self.active_capture() {
                let s = cap.elapsed.as_secs();
                format!("{:02}:{:02}:{:02}:00  ·  {} f", s / 3600, (s % 3600) / 60, s % 60, cap.frames)
            } else {
                format!("TC {tc_start}  ·  {canvas_w}×{canvas_h}")
            };
            c.txt(x + 10, fy + 6, w - 120, &elapsed, 11, true, if recording || streaming { RED } else { SOFT });
            c.text(
                x + w - 108,
                fy + 5,
                98,
                18,
                &format!("{} fps", self.capture_studio.frame_rate()),
                11,
                true,
                CYAN,
                2,
            );
        } else {
            c.txt(x + 10, fy + 6, w - 126, &format!("Cued: {scene_name}"), 11, false, AMBER);
            self.btn(c, x + w - 114, fy + 2, 106, 24, "pro:transition_exec", "Transition ->", 1);
        }
    }

    fn draw_pro_scenes_dock(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        scenes: &[(String, u32, u32, usize)],
        active_idx: usize,
    ) {
        let body = c.dock_pane(x, y, w, h, "SCENES", &format!("{} TOTAL", scenes.len()), SOFT);
        let ix = x + 8;
        let iw = w - 16;

        // Editable active scene name (`capedit:scene` for parity with Studio workflow)
        let scene_name = self.edit.extra.capture_scene.clone();
        self.cap_field(c, ix, body + 4, iw, 24, "capedit:scene", &scene_name, "Active scene name");

        self.pro_collections_refresh();
        let names = &self.pro_collections_cache;
        let shown_collection = self
            .pro_active_collection()
            .unwrap_or_else(|| "No collections".to_owned());
        let collection_label: String = format!("Collection: {shown_collection} ⇄")
            .chars()
            .take(28)
            .collect();
        self.btn(
            c,
            ix,
            body + 32,
            iw,
            22,
            if names.is_empty() { "" } else { "pro:collection_next" },
            &collection_label,
            0,
        );

        let list_y = body + 60;
        let foot_h = 32;
        let per_page = ((y + h - foot_h - list_y) / 28).max(1) as usize;
        let pages = scenes.len().div_ceil(per_page).max(1);
        self.pro_scene_page = self.pro_scene_page.min(pages - 1);
        let start = self.pro_scene_page * per_page;

        for (slot, (idx, (name, sw, sh, lcount))) in scenes
            .iter()
            .enumerate()
            .skip(start)
            .take(per_page)
            .enumerate()
        {
            let ry = list_y + slot as i32 * 28;
            let is_pgm = idx == active_idx;
            let is_pvw = idx == self.pro_preview_scene && !is_pgm;
            let label = format!("{name} ({lcount}L · {sw}×{sh})");
            let short: String = label.chars().take(24).collect();
            self.btn(
                c,
                ix,
                ry,
                iw,
                24,
                &format!("pro:scene:{idx}"),
                &short,
                if is_pgm { 2 } else if is_pvw { 0 } else { 3 },
            );
        }

        let fy = y + h - foot_h + 2;
        self.btn(c, ix, fy, (iw - 62).max(60), 24, "pro:scene_add", "+ Scene", 0);
        self.btn(c, ix + iw - 56, fy, 26, 24, if self.pro_scene_page > 0 { "pro:scene_prev" } else { "" }, "<", 0);
        self.btn(c, ix + iw - 26, fy, 26, 24, if self.pro_scene_page + 1 < pages { "pro:scene_next" } else { "" }, ">", 0);
    }

    fn draw_pro_sources_dock(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        layers: &[(String, String, bool)],
    ) {
        let body = c.dock_pane(
            x,
            y,
            w,
            h,
            "SOURCES & LAYERS",
            &format!("{} INPUTS", self.cap_sources.len()),
            SOFT,
        );
        let ix = x + 8;
        let iw = w - 16;

        // Layer stack field (`capedit:layers`)
        let layers_txt = self.edit.extra.capture_layers.clone();
        self.cap_field(c, ix, body + 4, iw, 24, "capedit:layers", &layers_txt, "Screen;Audio;Camera");

        // Web page source URL input + apply button (`capedit:cs_web_page_url`, `cs_web_page_apply`)
        let web_y = body + 32;
        let web_set_w = 40;
        let web_url_w = (iw - web_set_w - 4).max(76);
        let web_buf = self.cs_web_page_url_buf.clone();
        self.cap_field(
            c,
            ix,
            web_y,
            web_url_w,
            24,
            "capedit:cs_web_page_url",
            &web_buf,
            "Web page URL / path",
        );
        self.btn(
            c,
            ix + web_url_w + 4,
            web_y,
            web_set_w,
            24,
            "cs_web_page_apply",
            "Set",
            if self.capture_studio.selected_source().kind
                == crate::capture_studio_widgets::SourceKind::WebPage
            {
                2
            } else {
                0
            },
        );

        // Live capture source picker (`cap_src:0..3`, pagination, refresh)
        let src_y = body + 60;
        let src_pages = self.cap_sources.len().div_ceil(4).max(1);
        self.cap_src_page = self.cap_src_page.min(src_pages - 1);
        let page_start = self.cap_src_page * 4;
        let page_end = (page_start + 4).min(self.cap_sources.len());
        let bw = (iw - 6) / 2;
        for (slot, i) in (page_start..page_end).enumerate() {
            let src = &self.cap_sources[i];
            let label: String = src.label.chars().take(16).collect();
            let col = (slot % 2) as i32;
            let row = (slot / 2) as i32;
            self.btn(
                c,
                ix + col * (bw + 6),
                src_y + row * 28,
                bw,
                24,
                &format!("cap_src:{i}"),
                &label,
                if i == self.cap_idx { 2 } else { 0 },
            );
        }

        // Scene layer visibility list
        let fy = y + h - 30;
        let lay_y = src_y + 58;
        let max_layers = ((fy - 2 - lay_y) / 28).max(0) as usize;
        for (slot, (name, kind, visible)) in layers.iter().take(max_layers).enumerate() {
            let ry = lay_y + slot as i32 * 28;
            if ry + 24 > fy - 2 {
                break;
            }
            let eye = if *visible { "ON" } else { "OFF" };
            let txt: String = format!("{name} ({kind})").chars().take(24).collect();
            c.txt(ix + 2, ry + 5, iw - 54, &txt, 11, false, if *visible { WHITE } else { MUTED });
            self.btn(c, ix + iw - 48, ry, 48, 24, &format!("pro:layer_vis:{slot}"), eye, if *visible { 2 } else { 0 });
        }

        // Footer controls: Refresh, Add Source popup, Rescan, Pagination
        self.btn(c, ix, fy, 58, 24, "capture_refresh", "Refresh", 0);
        self.btn(c, ix + 62, fy, 68, 24, "cap_src_mgr_open", "+ Source", 2);
        self.btn(c, ix + 134, fy, 56, 24, "cs_rescan", "Rescan", 0);
        self.btn(c, ix + iw - 52, fy, 24, 24, if self.cap_src_page > 0 { "cap_src_prev" } else { "" }, "<", 0);
        self.btn(c, ix + iw - 24, fy, 24, 24, if self.cap_src_page + 1 < src_pages { "cap_src_next" } else { "" }, ">", 0);
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_pro_audio_mixer_dock(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        track_count: u64,
        tracks: &[(u64, bool, f64)],
        track_levels: &std::collections::BTreeMap<u64, (f32, f32)>,
        loudness_meters: &std::collections::BTreeMap<u64, crate::planner::LiveLoudnessReading>,
    ) {
        let target_lufs = self.studio_settings.get_float("audio.target_lufs").unwrap_or(-23.0);
        let (lufs_badge, lufs_col) = match track_levels.get(&1).copied() {
            Some((lvl, _)) if lvl > 0.0001 => {
                let db = (20.0 * lvl.log10()).clamp(-60.0, 0.0);
                (format!("{db:+.1} LUFS"), GREEN)
            }
            _ => (format!("{target_lufs:.0} LUFS"), SOFT),
        };
        let body = c.dock_pane(
            x,
            y,
            w,
            h,
            "AUDIO MIXER",
            &lufs_badge,
            lufs_col,
        );
        let ix = x + 8;
        let iw = w - 16;

        if let Some(source) = self.pro_loudness_source.clone() {
            self.draw_loudness_controls(c, ix, body + 3, iw, &source);
            return;
        }
        let foot_h = 30;
        // Studio dock geometry (docs/live-loudness.md): add one 16 px
        // reading line to the 70 px strip. Program is track 1, inputs follow.
        let row_h = if loudness_meters.is_empty() { 70 } else { 86 };
        let visible_rows = ((y + h - foot_h - body - 4) / row_h).max(1) as usize;
        let pages = tracks.len().div_ceil(visible_rows).max(1);
        self.pro_mixer_page = self.pro_mixer_page.min(pages - 1);
        let start = self.pro_mixer_page * visible_rows;
        let monitoring_dev = self
            .studio_settings
            .get_text("audio.monitoring_device")
            .unwrap_or_else(|_| "Default".into());
        let monitoring_muted = matches!(
            monitoring_dev.trim().to_ascii_lowercase().as_str(),
            "disabled" | "none" | "off"
        );
        let preview_peak = if monitoring_muted {
            0.0
        } else {
            self.preview_audio.recent_peak as f32 / 32768.0
        };
        let any_solo = !self.pro_solo_tracks.is_empty();
        let any_input_solo = self.pro_solo_tracks.iter().any(|&t| t >= 2);
        let labels = self.mcp.studio_audio_labels();
        let balance_map = self.mcp.studio_audio_balance_snapshot();

        for (slot, &(track_id, muted, gain_db)) in tracks
            .iter()
            .skip(start)
            .take(visible_rows)
            .enumerate()
        {
            let ry = body + 4 + slot as i32 * row_h;
            let solo = self.pro_solo_tracks.contains(&track_id);
            let solo_gated = any_solo
                && if track_id == 1 {
                    false
                } else if any_input_solo {
                    !solo
                } else {
                    true
                };
            let eff_muted = muted || solo_gated;
            let track_name = labels.get((track_id - 1) as usize).map(String::as_str).unwrap_or(match track_id {
                1 => "Master / Desktop",
                2 => "Mic / Aux 1",
                3 => "Media / Capture",
                4 => "Monitoring Bus",
                _ => "Aux Channel",
            });
            let bal_cfg = balance_map.get(&track_id).copied().unwrap_or_default();
            let db_label = format!("{:+.1} dB", gain_db);
            // The live loudness filter's input and output meters, when this
            // track's source runs the filter. Green once the output holds the
            // target; soft while it is still moving or the block is silent.
            let loudness = loudness_meters.get(&track_id);
            let badge = loudness.map(|reading| {
                let fmt = |value: Option<f64>| match value {
                    Some(v) if v.is_finite() => format!("{v:+.1}"),
                    _ => "-".to_owned(),
                };
                format!("IN {} OUT {} LUFS", fmt(reading.input_lufs), fmt(reading.output_lufs))
            });
            // Reserve the 56 px gain badge and a 6 px gap. Text width
            // cannot be negative when the dock is narrower than the badge.
            c.txt(ix, ry + 1, (iw - 62).max(0), &format!("T{track_id} {track_name}"), 11, true, if eff_muted { MUTED } else { WHITE });
            c.text(ix + iw - 56, ry + 1, 56, 15, &db_label, 11, false, if gain_db > 0.0 { AMBER } else { SOFT }, 2);
            if let (Some(text), Some(reading)) = (&badge, loudness) {
                // EBU R 128 live programme tolerance is ±1 LU.
                let on_target = reading.output_lufs.is_some_and(|out| (out - reading.target_lufs).abs() <= 1.0);
                let color = if reading.bypass { AMBER } else if on_target { GREEN } else { SOFT };
                let suffix = if reading.bypass { "Bypass".to_string() } else { format!("Target {:.1}", reading.target_lufs) };
                c.txt(ix, ry + 68, iw, &format!("{text}   {suffix}"), 11, false, color);
            }

            // Real segmented broadcast PPM meter bar: strictly measured signal only (0.0 when idle).
            let (lvl, pk) = if eff_muted {
                (0.0f32, 0.0f32)
            } else if let Some(&(ml, mp)) = track_levels.get(&track_id) {
                (ml.clamp(0.0, 1.0), mp.clamp(0.0, 1.0))
            } else if track_id == 1 && preview_peak > 0.0 {
                let scale = 10.0_f32.powf((gain_db as f32) / 20.0);
                let scaled = (preview_peak * scale).clamp(0.0, 1.0);
                (scaled, scaled)
            } else {
                (0.0f32, 0.0f32)
            };
            let bx = ix + iw - 112;
            let meter_w = if track_id > 1 {
                self.btn(c, bx - 58, ry + 14, 54, 24, &format!("pro:loudness:{track_id}"), "LUFS", if loudness.is_some() { 2 } else { 0 });
                iw - 174
            } else {
                iw - 116
            };
            c.meter_h(ix, ry + 17, meter_w, 18, lvl, pk, eff_muted);

            // Precision dB steppers + Mute / Solo controls (>= 24x24)
            self.btn(c, bx, ry + 14, 24, 24, &format!("pro:gain_dn:{track_id}"), "-", 0);
            self.btn(c, bx + 28, ry + 14, 24, 24, &format!("pro:gain_up:{track_id}"), "+", 0);
            self.btn(c, bx + 56, ry + 14, 26, 24, &format!("pro:mute:{track_id}"), "M", if muted { 4 } else { 0 });
            self.btn(c, bx + 86, ry + 14, 26, 24, &format!("pro:solo:{track_id}"), "S", if solo { 2 } else { 0 });

            // Per-source balance/pan, pan law, mono downmix, and sync offset strip (>= 24px tall)
            let cy = ry + 42;
            let bal_pct = (bal_cfg.balance * 100.0).round() as i32;
            let bal_lbl = if bal_pct == 0 {
                "C".to_owned()
            } else if bal_pct < 0 {
                format!("L{}", -bal_pct)
            } else {
                format!("R{bal_pct}")
            };
            let law_lbl = match bal_cfg.pan_law {
                disc_library::studio_audio_mixer::PanLaw::Balance => "BAL",
                disc_library::studio_audio_mixer::PanLaw::ConstantPower => "PWR",
                disc_library::studio_audio_mixer::PanLaw::EqualPowerBalance => "COS",
            };
            let sync_lbl = if bal_cfg.sync_offset_ms.abs() < 0.05 {
                "0ms".to_owned()
            } else {
                format!("{:+.0}ms", bal_cfg.sync_offset_ms)
            };
            let mut cx = ix;
            self.btn(c, cx, cy, 24, 24, &format!("pro:bal_l:{track_id}"), "<", 0);
            cx += 26;
            self.btn(c, cx, cy, 32, 24, &format!("pro:bal_c:{track_id}"), &bal_lbl, if bal_pct != 0 { 2 } else { 0 });
            cx += 34;
            self.btn(c, cx, cy, 24, 24, &format!("pro:bal_r:{track_id}"), ">", 0);
            cx += 28;
            self.btn(
                c,
                cx,
                cy,
                34,
                24,
                &format!("pro:pan_law:{track_id}"),
                law_lbl,
                if bal_cfg.pan_law != disc_library::studio_audio_mixer::PanLaw::Balance { 2 } else { 0 },
            );
            cx += 38;
            self.btn(
                c,
                cx,
                cy,
                40,
                24,
                &format!("pro:mono:{track_id}"),
                "MONO",
                if bal_cfg.mono_downmix { 2 } else { 0 },
            );
            cx += 44;
            let sync_badge_w = (ix + iw - cx - 60).max(38);
            self.btn(c, cx, cy, 28, 24, &format!("pro:sync_dn:{track_id}"), "-ms", 0);
            cx += 30;
            self.btn(
                c,
                cx,
                cy,
                sync_badge_w,
                24,
                &format!("pro:sync_zero:{track_id}"),
                &sync_lbl,
                if bal_cfg.sync_offset_ms.abs() >= 0.05 { 2 } else { 0 },
            );
            cx += sync_badge_w + 2;
            self.btn(c, cx, cy, 28, 24, &format!("pro:sync_up:{track_id}"), "+ms", 0);
        }

        let fy = y + h - foot_h + 2;
        let eq = self.studio_settings.get_bool("audio.eq_enabled").unwrap_or(false);
        let lim = self.studio_settings.get_bool("audio.limiter_enabled").unwrap_or(true);
        let ar = self
            .studio_settings
            .get_text("audio.restoration_preset")
            .unwrap_or_else(|_| "off".into());
        let ar_lbl = match ar.as_str() {
            "voice" => "FX:Voice",
            "broadcast" => "FX:Bcast",
            "vinyl_tape" => "FX:Tape",
            "aggressive" => "FX:Max",
            _ => "FX:Off",
        };
        c.txt(
            ix,
            fy + 6,
            (iw - 208).max(36),
            &format!("{track_count}ch · EQ{} · Lim{}", if eq { "+" } else { "-" }, if lim { "+" } else { "-" }),
            11,
            false,
            MUTED,
        );
        self.btn(c, ix + iw - 202, fy, 74, 24, "pro:cycle_audio_restore", ar_lbl, if ar != "off" { 2 } else { 0 });
        self.btn(c, ix + iw - 124, fy, 64, 24, "cfg:open_audio", "Audio", 0);
        self.btn(c, ix + iw - 56, fy, 26, 24, if self.pro_mixer_page > 0 { "pro:mix_prev" } else { "" }, "<", 0);
        self.btn(c, ix + iw - 26, fy, 26, 24, if self.pro_mixer_page + 1 < pages { "pro:mix_next" } else { "" }, ">", 0);
    }

    fn source_filter_document(&self) -> R<serde_json::Value> {
        let text = self.studio_settings.get_text("audio.source_filters_json").map_err(|e| e.to_string())?;
        if text.trim().is_empty() {
            Ok(serde_json::json!({}))
        } else {
            serde_json::from_str(&text).map_err(|e| e.to_string())
        }
    }

    fn draw_loudness_controls(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, source: &str) {
        let filters = self.source_filter_document().unwrap_or_default();
        let cfg = &filters[source];
        let enabled = cfg["loudness_enabled"].as_bool().unwrap_or(false);
        let bypass = cfg["loudness_bypass"].as_bool().unwrap_or(false);
        c.txt(x, y + 4, w - 60, &format!("LUFS · {source}"), 12, true, WHITE);
        self.btn(c, x + w - 56, y, 56, 24, "pro:loudness:done", "Back", 0);
        let half = (w - 4) / 2;
        self.btn(c, x, y + 25, half, 24, "pro:loudness:enabled", if enabled { "Enabled" } else { "Off" }, if enabled { 2 } else { 0 });
        self.btn(c, x + half + 4, y + 25, half, 24, "pro:loudness:bypass", "Bypass", if bypass { 4 } else { 0 });
        for (i, (field, label, unit, default)) in [
            ("target_lufs", "Target", "LUFS", -23.0),
            ("ceiling_dbtp", "Ceiling", "dBTP", -1.0),
            ("response_ms", "Response", "ms", 400.0),
        ].into_iter().enumerate() {
            let row = y + 51 + i as i32 * 25;
            let value = cfg[format!("loudness_{field}")].as_f64().unwrap_or(default);
            c.txt(x, row + 4, w - 64, &format!("{label}  {value:.1} {unit}"), 11, false, SOFT);
            self.btn(c, x + w - 60, row, 28, 24, &format!("pro:loudness:{field}:-"), "-", 0);
            self.btn(c, x + w - 28, row, 28, 24, &format!("pro:loudness:{field}:+"), "+", 0);
        }
        let layout = cfg["loudness_channel_positions"]
            .as_array()
            .map(|positions| format!("{} speaker positions", positions.len()))
            .unwrap_or_else(|| "standard channel layout".into());
        c.txt(x, y + 130, w - 112, &format!("Layout · {layout}"), 11, false, SOFT);
        self.btn(
            c,
            x + w - 108,
            y + 126,
            108,
            24,
            "cfg:open_audio",
            "Layout",
            0,
        );
        if let Some(context) = cfg["loudness_render_context"].as_object() {
            let configuration = context
                .get("loudspeaker_configuration")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown configuration");
            let algorithm = context
                .get("rendering_algorithm")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown method");
            c.txt(
                x,
                y + 155,
                w,
                &format!("Rendered · {configuration} · {algorithm}"),
                10,
                false,
                MUTED,
            );
        }
    }

    fn loudness_action(&mut self, action: &str) -> R<()> {
        if action == "done" {
            self.pro_loudness_source = None;
            return Ok(());
        }
        let mut filters = self.source_filter_document()?;
        if let Ok(track) = action.parse::<u64>() {
            let source = self.mcp.studio_filter_key(track);
            let alias = format!("track:{track}");
            self.pro_loudness_source = Some(if filters.get(&source).is_some() {
                source
            } else if source == "desktop" && filters.get("track:1").is_some() {
                "track:1".into()
            } else if filters.get(&alias).is_some() {
                alias
            } else {
                source
            });
            return Ok(());
        }
        let source = self.pro_loudness_source.as_ref().ok_or("Select a mixer source")?;
        let cfg = &mut filters[source];
        let (field, direction) = action.split_once(':').unwrap_or((action, ""));
        let key = format!("loudness_{field}");
        let current = &cfg[&key];
        let value = match field {
            "enabled" | "bypass" => serde_json::json!(!current.as_bool().unwrap_or(false)),
            _ => {
                let (default, step) = match field {
                    "target_lufs" => (-23.0, 0.5),
                    "ceiling_dbtp" => (-1.0, 0.1),
                    "response_ms" => (400.0, 50.0),
                    _ => return Err("Unknown loudness parameter".into()),
                };
                let next = current.as_f64().unwrap_or(default) + if direction == "-" { -step } else { step };
                // Zero milliseconds selects immediate gain changes.
                serde_json::json!(if field == "response_ms" { next.max(0.0) } else { next })
            }
        };
        cfg[key] = value;
        self.apply_studio_json_setting("audio.source_filters_json", &filters.to_string())
    }

    fn draw_pro_controls_dock(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        recording: bool,
        streaming: bool,
        vcam: bool,
        replay_armed: bool,
        container: &str,
    ) {
        let active_capture = self.active_capture();
        let pause = active_capture
            .as_ref()
            .and_then(|cap| cap.pause.clone())
            .or_else(|| {
                crate::recording_pause::active_controller()
                    .ok()
                    .and_then(|controller| controller.lock().ok().map(|guard| guard.status()))
            });
        let paused = pause
            .as_ref()
            .is_some_and(|status| status.state == crate::recording_pause::PauseState::Paused);
        let badge = if paused {
            format!(
                "PAUSED {}",
                pause
                    .as_ref()
                    .map(|status| crate::recording_pause::format_clock(status.paused_duration))
                    .unwrap_or_else(|| "00:00".into())
            )
        } else {
            container.replace('_', " ").to_uppercase()
        };
        let body = c.dock_pane(
            x,
            y,
            w,
            h,
            "TRANSITIONS & BROADCAST CONTROLS",
            &badge,
            CYAN,
        );
        let ix = x + 10;
        let iw = w - 20;

        // Scene Transitions segmented row + duration stepper + Container quick
        // switcher + Broadcast Transport & Chapter Marker Controls.
        // Choose row geometry strictly from available interior height so every
        // hit target stays >= 24px tall and never overflows the dock bounds.
        let tr = self.capture_studio.transition();
        let duration = match tr {
            crate::capture_studio_widgets::SceneTransition::Cut => "Instant".to_owned(),
            crate::capture_studio_widgets::SceneTransition::Stinger
                if self.studio_settings.get_with_origin("video.transition_duration_ms")
                    .is_ok_and(|(_, origin)| matches!(origin, crate::settings_registry::Origin::BuiltInDefault
                        | crate::settings_registry::Origin::ModePreset)) => "Clip length".to_owned(),
            _ => format!("{} ms", self.studio_settings.get_int("video.transition_duration_ms").unwrap_or(300)),
        };
        let avail = (y + h - 4) - body;
        let transitions = [
            ("cs_transition:cut", "Cut", tr == crate::capture_studio_widgets::SceneTransition::Cut),
            ("cs_transition:fade", "Fade", tr == crate::capture_studio_widgets::SceneTransition::Fade),
            ("cs_transition:swipe", "Swipe", tr == crate::capture_studio_widgets::SceneTransition::Swipe),
            ("cs_transition:luma_wipe", "Luma", tr == crate::capture_studio_widgets::SceneTransition::LumaWipe),
            ("cfg:transitions", "More…", matches!(tr, crate::capture_studio_widgets::SceneTransition::Slide
                | crate::capture_studio_widgets::SceneTransition::Stinger
                | crate::capture_studio_widgets::SceneTransition::FadeToColor)),
        ];
        let containers = [
            ("pro:container:hybrid_mp4", "Hybrid MP4", container == "hybrid_mp4"),
            ("pro:container:mp4", "MP4", container == "mp4"),
            ("pro:container:mkv", "MKV", container == "mkv"),
            ("pro:container:mov", "MOV", container == "mov"),
            ("pro:container:ts", "MPEG-TS", container == "ts"),
        ];

        let camera = self.mcp.camera_status();
        let vcam_label = if !vcam {
            "Virtual Camera"
        } else if camera.active {
            "Camera live"
        } else if camera.detail.contains("unavailable") {
            "Cam unavailable"
        } else {
            "Camera armed"
        };
        let markers = self.mcp.studio_chapter_marker_count();
        let marker_label = if !recording {
            "Add Chapter Marker".to_owned()
        } else if paused || self.mcp.studio_recording_paused() {
            format!("Add Chapter Marker · paused · {markers}")
        } else {
            format!("Add Chapter Marker · {markers}")
        };
        let stream_label = if streaming { "Stop Streaming" } else { "Start Streaming" };
        let rec_label = if active_capture.as_ref().is_some_and(|h| h.frames == 0) {
            "Cancel wait"
        } else if recording { "Stop Recording" } else { "Start Recording" };
        let pause_label = if paused { "Resume" } else { "Pause" };
        let replay_label = if replay_armed { "Replay Buffer: On" } else { "Replay Buffer: Off" };

        if avail >= 188 {
            // Spacious / medium dock: 2 stacked segmented rows + 4×2 button grid
            // (with Record + Pause/Resume sharing Row 0 right slot).
            // Reserve the final row for direct camera routing wherever a
            // full-height row fits. Short docks retain the Settings controls.
            let camera_row = avail >= 212;
            let spacious = avail >= 240;
            let tr_h = if spacious { 26 } else { 24 };
            let label_y = if spacious { body + 3 } else { body + 2 };
            let tr_y = if spacious { body + 18 } else { body + 16 };
            c.txt(ix, label_y, iw - 110, "Scene transition", 11, true, SOFT);
            c.text(ix + iw - 106, label_y, 106, 15, &duration, 11, true, CYAN, 2);
            self.seg_row(c, ix, tr_y, iw, tr_h, &transitions);

            let cy = if spacious { body + 50 } else { body + 44 };
            self.seg_row(c, ix, cy, iw, 24, &containers);

            let ty = if spacious { body + 80 } else { body + 72 };
            let bw = (iw - 8) / 2;
            let bh = if spacious { 28 } else { 26 };
            let step = bh + if spacious { 6 } else { 3 };
            let pause_w = 62;
            let record_w = (bw - pause_w - 6).max(42);

            self.btn(c, ix, ty, bw, bh, "cs_stream", stream_label, if streaming { 4 } else { 0 });
            self.btn(c, ix + bw + 8, ty, record_w, bh, "capture_toggle", rec_label, if recording { 4 } else { 1 });
            self.btn(c, ix + bw + 8 + record_w + 6, ty, pause_w, bh, "capture_pause_toggle", pause_label, if paused { 2 } else { 0 });

            self.btn(c, ix, ty + step, bw, bh, "pro:replay_toggle", replay_label, if replay_armed { 2 } else { 0 });
            self.btn(c, ix + bw + 8, ty + step, bw, bh, "cs_clip", "Save Replay Clip", 0);

            self.btn(c, ix, ty + step * 2, bw, bh, "pro:vcam_toggle", vcam_label, if vcam { 2 } else { 0 });
            self.btn(c, ix + bw + 8, ty + step * 2, bw, bh, "cfg:open_broadcast", "All Studio Settings", 0);

            self.btn(c, ix, ty + step * 3, bw, bh, "pro:chapter_marker", &marker_label, if recording { 2 } else { 0 });
            self.btn(c, ix + bw + 8, ty + step * 3, bw, bh, "pro:split_recording", "Split Recording", if recording { 2 } else { 0 });
            if camera_row {
                let source = self.studio_settings.get_text("output.virtual_camera_source").unwrap_or_default();
                let row = ty + step * 4;
                c.text(ix, row, 65, 24, "Camera", 11, true, SOFT, 0);
                self.seg_row(c, ix + 66, row, iw - 66, 24, &[
                    ("pro:camera:program", "Program", source == "program"),
                    ("pro:camera:preview", "Preview", source == "preview"),
                    ("pro:camera:scene", "Pin preview", source == "scene"),
                ]);
            }
        } else if avail >= 147 {
            // Compact dock (176 <= h < 217): 2 stacked segmented rows + 3×3 button grid.
            c.txt(ix, body + 2, iw - 110, "Scene transition", 11, true, SOFT);
            c.text(ix + iw - 106, body + 2, 106, 14, &duration, 11, true, CYAN, 2);
            self.seg_row(c, ix, body + 16, iw, 24, &transitions);
            self.seg_row(c, ix, body + 43, iw, 24, &containers);

            let ty = body + 70;
            let bh = 24;
            let step = 26;
            let g3 = 6;
            let bw3 = (iw - g3 * 2) / 3;
            let bw3_last = iw - bw3 * 2 - g3 * 2;

            self.btn(c, ix, ty, bw3, bh, "cs_stream", stream_label, if streaming { 4 } else { 0 });
            self.btn(c, ix + bw3 + g3, ty, bw3, bh, "capture_toggle", rec_label, if recording { 4 } else { 1 });
            self.btn(c, ix + (bw3 + g3) * 2, ty, bw3_last, bh, "capture_pause_toggle", pause_label, if paused { 2 } else { 0 });

            self.btn(c, ix, ty + step, bw3, bh, "pro:replay_toggle", replay_label, if replay_armed { 2 } else { 0 });
            self.btn(c, ix + bw3 + g3, ty + step, bw3, bh, "cs_clip", "Save Replay Clip", 0);
            self.btn(c, ix + (bw3 + g3) * 2, ty + step, bw3_last, bh, "pro:vcam_toggle", vcam_label, if vcam { 2 } else { 0 });

            self.btn(c, ix, ty + step * 2, bw3, bh, "cfg:open_broadcast", "Studio Settings", 0);
            self.btn(c, ix + bw3 + g3, ty + step * 2, bw3, bh, "pro:chapter_marker", &marker_label, if recording { 2 } else { 0 });
            self.btn(c, ix + (bw3 + g3) * 2, ty + step * 2, bw3_last, bh, "pro:split_recording", "Split Recording", if recording { 2 } else { 0 });
        } else {
            // Short half-height dock (h < 176): side-by-side transition + container rows
            // and 2 button rows (5 + 4) so all 9 controls stay >= 24px and inside bounds.
            let g = 6;
            let tr_w = (iw * 44) / 100;
            let ct_w = iw - tr_w - g;
            self.btn(c, ix, body + 4, tr_w, 24, "cfg:transitions", "Transitions…", 2);
            self.seg_row(c, ix + tr_w + g, body + 4, ct_w, 24, &containers);

            let ty = body + 32;
            let bh = 24;
            let step = 27;
            let bw5 = (iw - g * 4) / 5;
            let bw5_last = iw - bw5 * 4 - g * 4;
            let bw4 = (iw - g * 3) / 4;
            let bw4_last = iw - bw4 * 3 - g * 3;

            self.btn(c, ix, ty, bw5, bh, "cs_stream", stream_label, if streaming { 4 } else { 0 });
            self.btn(c, ix + bw5 + g, ty, bw5, bh, "capture_toggle", rec_label, if recording { 4 } else { 1 });
            self.btn(c, ix + (bw5 + g) * 2, ty, bw5, bh, "capture_pause_toggle", pause_label, if paused { 2 } else { 0 });
            self.btn(c, ix + (bw5 + g) * 3, ty, bw5, bh, "pro:replay_toggle", replay_label, if replay_armed { 2 } else { 0 });
            self.btn(c, ix + (bw5 + g) * 4, ty, bw5_last, bh, "cs_clip", "Save Clip", 0);

            self.btn(c, ix, ty + step, bw4, bh, "pro:vcam_toggle", vcam_label, if vcam { 2 } else { 0 });
            self.btn(c, ix + bw4 + g, ty + step, bw4, bh, "cfg:open_broadcast", "Settings", 0);
            self.btn(c, ix + (bw4 + g) * 2, ty + step, bw4, bh, "pro:chapter_marker", &marker_label, if recording { 2 } else { 0 });
            self.btn(c, ix + (bw4 + g) * 3, ty + step, bw4_last, bh, "pro:split_recording", "Split Rec", if recording { 2 } else { 0 });
        }
    }

    fn draw_pro_nle_color_dock(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, h: i32) {
        let body = c.dock_pane(x, y, w, h, "NLE INTERCHANGE · COLOR · TIMECODE · PROXIES", "EDIT-READY", CYAN);
        let ix = x + 12;
        let iw = w - 24;
        let half = (iw - 12) / 2;

        let timing = self.studio_settings.get_text("nle.frame_timing").unwrap_or_else(|_| "cfr".into());
        let drop_frame = self.studio_settings.get_bool("nle.timecode_drop_frame").unwrap_or(false);
        let primaries = self.studio_settings.get_text("nle.color_primaries").unwrap_or_else(|_| "bt709".into());
        let transfer = self.studio_settings.get_text("nle.transfer_function").unwrap_or_else(|_| "bt709".into());
        let proxy_on = self.studio_settings.get_bool("nle.proxy_enabled").unwrap_or(false);
        let proxy_codec = self.studio_settings.get_text("nle.proxy_codec").unwrap_or_else(|_| "h264_intra".into());
        let interchange = self.studio_settings.get_text("nle.interchange_format").unwrap_or_else(|_| "edl_cmx3600".into());
        let audio_codec = self.studio_settings.get_text("nle.audio_codec").unwrap_or_else(|_| "pcm_s24le".into());
        let chapters = self.studio_settings.get_bool("nle.chapter_markers").unwrap_or(true);
        let colr_atom = self.studio_settings.get_bool("nle.write_nclx_colr_atom").unwrap_or(true);

        // Row 1: Frame Timing & Timecode
        c.txt(ix, body + 8, half, "Frame timing (Strict CFR recommended)", 12, true, WHITE);
        self.seg_row(
            c,
            ix,
            body + 26,
            half,
            26,
            &[
                ("pro:set:nle.frame_timing:cfr", "Strict CFR", timing == "cfr"),
                ("pro:set:nle.frame_timing:vfr", "VFR", timing == "vfr"),
            ],
        );
        c.txt(ix + half + 12, body + 8, half, "Timecode counting", 12, true, WHITE);
        self.seg_row(
            c,
            ix + half + 12,
            body + 26,
            half,
            26,
            &[
                ("pro:set:nle.timecode_drop_frame:false", "Non-Drop (NDF)", !drop_frame),
                ("pro:set:nle.timecode_drop_frame:true", "Drop-Frame (DF)", drop_frame),
            ],
        );

        // Row 2: Color Primaries & Transfer Curve
        let r2 = body + 64;
        c.txt(ix, r2, half, "Color primaries", 12, true, WHITE);
        self.seg_row(
            c,
            ix,
            r2 + 18,
            half,
            26,
            &[
                ("pro:set:nle.color_primaries:bt709", "BT.709", primaries == "bt709"),
                ("pro:set:nle.color_primaries:bt2020", "BT.2020", primaries == "bt2020"),
                ("pro:set:nle.color_primaries:dci_p3", "DCI-P3", primaries == "dci_p3"),
            ],
        );
        c.txt(ix + half + 12, r2, half, "Transfer function / HDR", 12, true, WHITE);
        self.seg_row(
            c,
            ix + half + 12,
            r2 + 18,
            half,
            26,
            &[
                ("pro:set:nle.transfer_function:bt709", "SDR 709", transfer == "bt709"),
                ("pro:set:nle.transfer_function:pq_st2084", "PQ HDR10", transfer == "pq_st2084"),
                ("pro:set:nle.transfer_function:hlg", "HLG", transfer == "hlg"),
            ],
        );

        // Row 3: Interchange Export & Edit-Ready Audio
        let r3 = body + 120;
        c.txt(ix, r3, half, "Timeline interchange export", 12, true, WHITE);
        self.seg_row(
            c,
            ix,
            r3 + 18,
            half,
            26,
            &[
                ("pro:set:nle.interchange_format:edl_cmx3600", "EDL", interchange == "edl_cmx3600"),
                ("pro:set:nle.interchange_format:fcpxml", "XML", interchange == "fcpxml"),
                ("pro:set:nle.interchange_format:aaf", "AAF", interchange == "aaf"),
                ("pro:set:nle.interchange_format:all", "All", interchange == "all"),
            ],
        );
        c.txt(ix + half + 12, r3, half, "Multi-track edit audio", 12, true, WHITE);
        self.seg_row(
            c,
            ix + half + 12,
            r3 + 18,
            half,
            26,
            &[
                ("pro:set:nle.audio_codec:pcm_s24le", "PCM 24b", audio_codec == "pcm_s24le"),
                ("pro:set:nle.audio_codec:pcm_s16le", "PCM 16b", audio_codec == "pcm_s16le"),
                ("pro:set:nle.audio_codec:aac", "AAC", audio_codec == "aac"),
                ("pro:set:nle.audio_codec:flac", "FLAC", audio_codec == "flac"),
            ],
        );

        // Row 4: Proxies, Atoms, Chapters + Direct jump to Settings NLE & Color
        let r4 = body + 178;
        c.txt(ix, r4, half, "Proxy media codec", 12, true, WHITE);
        self.seg_row(
            c,
            ix,
            r4 + 18,
            half,
            26,
            &[
                ("pro:set:nle.proxy_codec:h264_intra", "H.264 Intra", proxy_codec == "h264_intra"),
                ("pro:set:nle.proxy_codec:hevc_intra", "HEVC Intra", proxy_codec == "hevc_intra"),
            ],
        );
        let b3 = (half - 8) / 3;
        self.btn(
            c,
            ix + half + 12,
            r4 + 18,
            b3,
            26,
            if proxy_on { "pro:set:nle.proxy_enabled:false" } else { "pro:set:nle.proxy_enabled:true" },
            if proxy_on { "Proxies: On" } else { "Proxies: Off" },
            if proxy_on { 2 } else { 0 },
        );
        self.btn(
            c,
            ix + half + 12 + b3 + 4,
            r4 + 18,
            b3,
            26,
            if colr_atom { "pro:set:nle.write_nclx_colr_atom:false" } else { "pro:set:nle.write_nclx_colr_atom:true" },
            if colr_atom { "NCLX: On" } else { "NCLX: Off" },
            if colr_atom { 2 } else { 0 },
        );
        self.btn(
            c,
            ix + half + 12 + (b3 + 4) * 2,
            r4 + 18,
            half - (b3 + 4) * 2,
            26,
            if chapters { "pro:set:nle.chapter_markers:false" } else { "pro:set:nle.chapter_markers:true" },
            if chapters { "Chapters: On" } else { "Chapters: Off" },
            if chapters { 2 } else { 0 },
        );

        let filter_preset = self
            .studio_settings
            .get_text("video.filter_preset")
            .unwrap_or_else(|_| "none".into());
        let lower_third_on = !self
            .studio_settings
            .get_text("video.overlay_lower_third")
            .unwrap_or_default()
            .trim()
            .is_empty();
        let ad_skip = self
            .studio_settings
            .get_bool("capture.auto_skip_ads")
            .unwrap_or(false);
        let ad_enter = self
            .studio_settings
            .get_int("capture.ad_skip_enter_frames")
            .unwrap_or(6)
            .max(1);
        let ad_resume = self
            .studio_settings
            .get_int("capture.ad_skip_resume_frames")
            .unwrap_or(4)
            .max(1);
        let live_vsr = self
            .studio_settings
            .get_bool("upscale.capture_live_vsr")
            .unwrap_or(true);

        let r5 = y + h - 38;
        // Row 5 (when vertical space permits): Live 16-bit Video Filter Grade + Motion-Graphics Lower-Third + Ad Skip + Live VSR
        let r5_fx = body + 228;
        if r5_fx + 44 <= r5 {
            c.txt(ix, r5_fx, half, "Live 16-bit video filter grade", 12, true, WHITE);
            self.seg_row(
                c,
                ix,
                r5_fx + 18,
                half,
                24,
                &[
                    ("pro:set:video.filter_preset:none", "None", filter_preset == "none"),
                    ("pro:set:video.filter_preset:cinema_warm", "Warm", filter_preset == "cinema_warm"),
                    ("pro:set:video.filter_preset:broadcast_crisp", "Crisp", filter_preset == "broadcast_crisp"),
                    ("pro:set:video.filter_preset:noir", "Noir", filter_preset == "noir"),
                    ("pro:set:video.filter_preset:hdr_punch", "HDR+", filter_preset == "hdr_punch"),
                ],
            );
            c.txt(ix + half + 12, r5_fx, half, "Live overlays, Ad Auto-Skip & VSR", 12, true, WHITE);
            let tb3 = (half - 8) / 3;
            self.btn(
                c,
                ix + half + 12,
                r5_fx + 18,
                tb3,
                24,
                "pro:toggle_lower_third",
                if lower_third_on { "Lower-3rd: On" } else { "Lower-3rd: Off" },
                if lower_third_on { 2 } else { 0 },
            );
            self.btn(
                c,
                ix + half + 12 + tb3 + 4,
                r5_fx + 18,
                tb3,
                24,
                if ad_skip { "pro:set:capture.auto_skip_ads:false" } else { "pro:set:capture.auto_skip_ads:true" },
                if ad_skip { "Ad Skip: On" } else { "Ad Skip: Off" },
                if ad_skip { 2 } else { 0 },
            );
            self.btn(
                c,
                ix + half + 12 + (tb3 + 4) * 2,
                r5_fx + 18,
                half - (tb3 + 4) * 2,
                24,
                if live_vsr { "pro:set:upscale.capture_live_vsr:false" } else { "pro:set:upscale.capture_live_vsr:true" },
                if live_vsr { "Live VSR: On" } else { "Live VSR: Off" },
                if live_vsr { 2 } else { 0 },
            );
        }

        let nle_w = if iw >= 680 { 186 } else { 210 };
        let ops_w = if iw >= 680 { 130 } else { 190 };
        self.btn(c, ix, r5, nle_w, 28, "cfg:open_nle", "All NLE & Color Settings", 1);
        self.btn(c, ix + nle_w + 8, r5, ops_w, 28, "operations_page", if iw >= 680 { "Operations" } else { "Open Timeline / Operations" }, 0);
        if iw >= 680 {
            let enter_lbl = format!("Ad In: {ad_enter}");
            let resume_lbl = format!("Ad Out: {ad_resume}");
            let right_end = ix + iw;
            let resume_x = right_end - 158;
            let enter_x = resume_x - 160;
            self.btn(c, enter_x, r5, 26, 28, "pro:dec:capture.ad_skip_enter_frames", "−", 0);
            self.btn(c, enter_x + 28, r5, 96, 28, "pro:ad_skip_settings", &enter_lbl, if ad_skip { 2 } else { 0 });
            self.btn(c, enter_x + 126, r5, 26, 28, "pro:inc:capture.ad_skip_enter_frames", "+", 0);
            self.btn(c, resume_x, r5, 26, 28, "pro:dec:capture.ad_skip_resume_frames", "−", 0);
            self.btn(c, resume_x + 28, r5, 102, 28, "pro:ad_skip_settings", &resume_lbl, if ad_skip { 2 } else { 0 });
            self.btn(c, resume_x + 132, r5, 26, 28, "pro:inc:capture.ad_skip_resume_frames", "+", 0);
        }
    }

    fn take_program_scene(&mut self, target: usize) -> R<()> {
        let (_, from, _) = self.mcp.studio_scenes_snapshot()?;
        let (value, effect) = self.mcp.studio_scene_transition(&target.to_string())?;
        let duration = effect.duration_of();
        let label = crate::bridge::transition::label(&effect);
        self.pro_gui_transition = (duration > 0 && from != target)
            .then(|| (from, target, effect, std::time::Instant::now()));
        self.status = format!("Program · {} · {label} · {duration} ms", value["name"].as_str().unwrap_or("Scene"));
        Ok(())
    }

    fn handle_pro_studio_action(&mut self, key: &str) -> Option<R<()>> {
        if let Some(action) = key.strip_prefix("pro:loudness:") {
            return Some(self.loudness_action(action));
        }
        if let Some(source) = key.strip_prefix("pro:camera:") {
            return Some((|| {
                let mut request = serde_json::json!({"source":source});
                if source == "scene" {
                    let (scenes, _, _) = self.mcp.studio_scenes_snapshot()?;
                    let index = self.mcp.preview_index().ok_or("Cue a scene in Preview")?;
                    let scene = scenes.get(index).ok_or("Preview scene is unavailable")?;
                    request["scene"] = serde_json::json!(scene.0);
                }
                let camera = self.mcp.studio_camera(request)?;
                self.reload_studio_settings_from_disk()?;
                self.status = format!("Camera · {source} · {} · {}",
                    camera["resolved_scene"].as_str().unwrap_or_default(),
                    camera["status"].as_str().unwrap_or_default());
                Ok(())
            })());
        }
        if key == "pro:chapter_marker" {
            return Some(self.mcp.studio_add_chapter_marker(None).map(|value| {
                let marker = value.get("marker").unwrap_or(&value);
                let at = marker["at_ms"].as_u64().unwrap_or(0);
                self.status = format!(
                    "Chapter marker #{} dropped at {}.",
                    marker["id"].as_u64().unwrap_or(0),
                    format_duration_ms(at)
                );
            }));
        }
        if key == "pro:split_recording" {
            return Some(self.mcp.studio_split_recording().map(|value| {
                let at = value["at_ms"].as_u64().unwrap_or(0);
                self.status = format!(
                    "Recording split at {}.",
                    format_duration_ms(at)
                );
            }));
        }
        if let Some(layout) = key.strip_prefix("pro:layout:") {
            let val = crate::settings_registry::SettingValue::Text(layout.to_owned());
            if let Err(e) = self.studio_settings.set_user("pro.layout", val) {
                return Some(Err(e.to_string()));
            }
            if let Err(e) = crate::engine_cli::save_runtime_settings(&self.studio_settings) {
                return Some(Err(e));
            }
            self.status = format!("Studio dock layout switched to {}.", layout.replace('_', " "));
            return Some(Ok(()));
        }
        if let Some(container) = key.strip_prefix("pro:container:") {
            let val = crate::settings_registry::SettingValue::Text(container.to_owned());
            if let Err(e) = self.studio_settings.set_user("output.container", val) {
                return Some(Err(e.to_string()));
            }
            self.edit.extra.capture_container = container.to_owned();
            if let Err(e) = crate::engine_cli::save_runtime_settings(&self.studio_settings) {
                return Some(Err(e));
            }
            self.status = format!("Output container set to {}.", container.replace('_', " ").to_uppercase());
            return Some(Ok(()));
        }
        if let Some(rest) = key.strip_prefix("pro:set:") {
            if let Some((setting_key, raw_val)) = rest.split_once(':') {
                let res = self.apply_studio_json_setting(setting_key, raw_val);
                return Some(res);
            }
            return Some(Err("Malformed studio setting action".into()));
        }
        if let Some(setting_key) = key.strip_prefix("pro:inc:") {
            return self.handle_settings_studio_json_action(&format!("cfg:inc:{setting_key}"));
        }
        if let Some(setting_key) = key.strip_prefix("pro:dec:") {
            return self.handle_settings_studio_json_action(&format!("cfg:dec:{setting_key}"));
        }
        if key == "pro:ad_skip_settings" {
            let _ = self.commit_studio_json_edit();
            self.page = Page::Settings;
            self.settings_tab = 1;
            self.settings_page = 0;
            self.settings_search = "capture.ad_skip_".into();
            return Some(Ok(()));
        }
        if let Some(idx_str) = key.strip_prefix("pro:scene:") {
            if let Ok(idx) = idx_str.parse::<usize>() {
                if self.pro_studio_mode_enabled() {
                    if let Err(error) = self.mcp.set_preview_scene(Some(&idx.to_string())) {
                        return Some(Err(error));
                    }
                    self.pro_preview_scene = idx;
                    self.status = format!("Cued scene #{} in Preview. Click Transition to push to Program.", idx + 1);
                    return Some(Ok(()));
                }
                return Some(self.take_program_scene(idx));
            }
        }
        if let Some(idx_str) = key.strip_prefix("pro:layer_vis:") {
            if let Ok(idx) = idx_str.parse::<usize>() {
                self.pro_scene_frame_cache.clear();
                return Some(self.mcp.studio_toggle_layer_visible(idx).map(|on| {
                    self.status = format!("Layer {} is now {}.", idx + 1, if on { "visible" } else { "hidden" });
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:mute:") {
            if let Ok(track) = track_str.parse::<u64>() {
                return Some(self.mcp.studio_audio_mute(track, None).map(|v| {
                    let m = v["muted"].as_bool().unwrap_or(false);
                    self.status = format!("Audio track {track} {}.", if m { "muted" } else { "unmuted" });
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:solo:") {
            if let Ok(track) = track_str.parse::<u64>() {
                return Some(self.mcp.studio_audio_solo(track, None).map(|v| {
                    let s = v["solo"].as_bool().unwrap_or(false);
                    self.pro_solo_tracks = self.mcp.studio_solo_tracks_snapshot().into_iter().collect();
                    self.status = format!(
                        "Audio track {track} solo {} in live mixer.",
                        if s { "enabled" } else { "disabled" }
                    );
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:gain_up:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_snapshot()
                    .1
                    .into_iter()
                    .find(|(t, _, _)| *t == track)
                    .map(|(_, _, g)| g)
                    .unwrap_or(0.0);
                let next = cur + 2.0;
                return Some(self.mcp.studio_audio_gain(track, next).map(|_| {
                    self.status = format!("Audio track {track} gain {:+.1} dB.", next);
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:gain_dn:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_snapshot()
                    .1
                    .into_iter()
                    .find(|(t, _, _)| *t == track)
                    .map(|(_, _, g)| g)
                    .unwrap_or(0.0);
                let next = cur - 2.0;
                return Some(self.mcp.studio_audio_gain(track, next).map(|_| {
                    self.status = format!("Audio track {track} gain {:+.1} dB.", next);
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:bal_l:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_balance_snapshot()
                    .get(&track)
                    .map(|c| c.balance)
                    .unwrap_or(0.0);
                let next = ((cur - 0.1) * 100.0).round() / 100.0;
                let next = next.clamp(-1.0, 1.0);
                return Some(self.mcp.studio_audio_balance(track, next, None, None).map(|_| {
                    self.status = format!("Audio track {track} balance {:+.2}.", next);
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:bal_r:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_balance_snapshot()
                    .get(&track)
                    .map(|c| c.balance)
                    .unwrap_or(0.0);
                let next = ((cur + 0.1) * 100.0).round() / 100.0;
                let next = next.clamp(-1.0, 1.0);
                return Some(self.mcp.studio_audio_balance(track, next, None, None).map(|_| {
                    self.status = format!("Audio track {track} balance {:+.2}.", next);
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:bal_c:") {
            if let Ok(track) = track_str.parse::<u64>() {
                return Some(self.mcp.studio_audio_balance(track, 0.0, None, None).map(|_| {
                    self.status = format!("Audio track {track} balance centered.");
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:pan_law:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_balance_snapshot()
                    .get(&track)
                    .copied()
                    .unwrap_or_default();
                let next_law = match cur.pan_law {
                    disc_library::studio_audio_mixer::PanLaw::Balance => "constant_power",
                    disc_library::studio_audio_mixer::PanLaw::ConstantPower => "equal_power_balance",
                    disc_library::studio_audio_mixer::PanLaw::EqualPowerBalance => "balance",
                };
                return Some(
                    self.mcp
                        .studio_audio_balance(track, cur.balance, Some(next_law), None)
                        .map(|_| {
                            self.status = format!("Audio track {track} pan law: {next_law}.");
                        }),
                );
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:mono:") {
            if let Ok(track) = track_str.parse::<u64>() {
                return Some(self.mcp.studio_audio_mono_downmix(track, None, None).map(|v| {
                    let on = v["mono_downmix"].as_bool().unwrap_or(false);
                    self.status = format!(
                        "Audio track {track} mono downmix {}.",
                        if on { "enabled" } else { "disabled" }
                    );
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:sync_dn:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_balance_snapshot()
                    .get(&track)
                    .map(|c| c.sync_offset_ms)
                    .unwrap_or(0.0);
                let next = cur - 10.0;
                return Some(self.mcp.studio_audio_sync_offset(track, next, None).map(|_| {
                    self.status = format!("Audio track {track} sync offset {:+.0} ms.", next);
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:sync_up:") {
            if let Ok(track) = track_str.parse::<u64>() {
                let cur = self
                    .mcp
                    .studio_audio_balance_snapshot()
                    .get(&track)
                    .map(|c| c.sync_offset_ms)
                    .unwrap_or(0.0);
                let next = cur + 10.0;
                return Some(self.mcp.studio_audio_sync_offset(track, next, None).map(|_| {
                    self.status = format!("Audio track {track} sync offset {:+.0} ms.", next);
                }));
            }
        }
        if let Some(track_str) = key.strip_prefix("pro:sync_zero:") {
            if let Ok(track) = track_str.parse::<u64>() {
                return Some(self.mcp.studio_audio_sync_offset(track, 0.0, None).map(|_| {
                    self.status = format!("Audio track {track} sync offset reset to 0 ms.");
                }));
            }
        }
        match key {
            "pro:studio_mode" => {
                let next = !self.pro_studio_mode_enabled();
                Some(self.apply_studio_json_setting("studio.studio_mode", if next { "true" } else { "false" }))
            }
            "pro:transition_exec" => Some(self.take_program_scene(self.pro_preview_scene)),
            "pro:scene_add" => {
                let (scenes, _, _) = match self.mcp.studio_scenes_snapshot() {
                    Ok(snapshot) => snapshot,
                    Err(error) => return Some(Err(error)),
                };
                let name = format!("Scene_{}", scenes.len() + 1);
                self.pro_scene_frame_cache.clear();
                Some(self.mcp.studio_scene_new(&name, None, None).and_then(|_| {
                    self.mcp.set_preview_scene(Some(&name))?;
                    self.pro_preview_scene = scenes.len();
                    self.status = format!("Created studio scene '{name}'.");
                    Ok(())
                }))
            }
            "pro:collection_next" => {
                // Reload the shared settings first so the button advances from
                // the same collection the dock label shows.
                self.refresh_studio_settings_from_disk();
                self.pro_collections_refresh();
                let names: Vec<String> = self.pro_collections_cache.clone();
                if names.is_empty() {
                    // Report why the folder could not be read, the way a
                    // direct read of it does.
                    let message =
                        match crate::scene_collections::list(&self.pro_collections_directory()) {
                            Ok(_) => "No saved scene collections found.".to_owned(),
                            Err(error) => error,
                        };
                    self.status = message;
                    return Some(Ok(()));
                }
                // The button advances from the collection the dock shows, so
                // the label and the button never disagree.
                let shown = self
                    .pro_active_collection()
                    .unwrap_or_default();
                let next_index = names
                    .iter()
                    .position(|name| *name == shown)
                    .map(|index| (index + 1) % names.len())
                    .unwrap_or(0);
                let next = names[next_index].clone();
                let result = crate::engine_cli::operation(
                    "scene_collections",
                    &serde_json::json!({"action": "switch", "collection": next}).to_string(),
                );
                match result {
                    Ok(_) => {
                        if let Err(error) = self.mcp.studio_reload_scenes() {
                            return Some(Err(error));
                        }
                        let _ = self.reload_studio_settings_from_disk();
                        let (scenes, active_scene, _) = match self.mcp.studio_scenes_snapshot() {
                            Ok(snapshot) => snapshot,
                            Err(error) => return Some(Err(error)),
                        };
                        self.pro_preview_scene = active_scene.min(scenes.len().saturating_sub(1));
                        if let Err(error) = self.mcp.set_preview_scene(Some(&self.pro_preview_scene.to_string())) {
                            return Some(Err(error));
                        }
                        self.pro_scene_page = 0;
                        self.pro_scene_frame_cache.clear();
                        self.status = format!("Switched scene collection to '{next}'.");
                        Some(Ok(()))
                    }
                    Err(error) => {
                        self.status = error;
                        Some(Ok(()))
                    }
                }
            }
            "pro:scene_prev" => {
                self.pro_scene_page = self.pro_scene_page.saturating_sub(1);
                Some(Ok(()))
            }
            "pro:scene_next" => {
                self.pro_scene_page = self.pro_scene_page.saturating_add(1);
                Some(Ok(()))
            }
            "pro:mix_prev" => {
                self.pro_mixer_page = self.pro_mixer_page.saturating_sub(1);
                Some(Ok(()))
            }
            "pro:mix_next" => {
                self.pro_mixer_page = self.pro_mixer_page.saturating_add(1);
                Some(Ok(()))
            }
            "pro:replay_toggle" => {
                let next = !self
                    .studio_settings
                    .get_bool("output.replay_buffer_enabled")
                    .unwrap_or(true);
                Some(self.apply_studio_json_setting(
                    "output.replay_buffer_enabled",
                    if next { "true" } else { "false" },
                ))
            }
            "pro:vcam_toggle" => {
                let next = !self
                    .studio_settings
                    .get_bool("output.virtual_camera_enabled")
                    .unwrap_or(false);
                let res = self.apply_studio_json_setting(
                    "output.virtual_camera_enabled",
                    if next { "true" } else { "false" },
                );
                if res.is_ok() {
                    self.status = if !next {
                        "Virtual camera disabled.".into()
                    } else {
                        self.mcp.camera_status().detail
                    };
                }
                Some(res)
            }
            "pro:cycle_audio_restore" => {
                let cur = self
                    .studio_settings
                    .get_text("audio.restoration_preset")
                    .unwrap_or_else(|_| "off".into());
                let next = match cur.as_str() {
                    "off" => "voice",
                    "voice" => "broadcast",
                    "broadcast" => "vinyl_tape",
                    "vinyl_tape" => "aggressive",
                    _ => "off",
                };
                Some(self.apply_studio_json_setting("audio.restoration_preset", next))
            }
            "pro:toggle_lower_third" => {
                let cur = self
                    .studio_settings
                    .get_text("video.overlay_lower_third")
                    .unwrap_or_default();
                let next = if cur.trim().is_empty() {
                    "LIVE BROADCAST | Disc Library Studio"
                } else {
                    ""
                };
                Some(self.apply_studio_json_setting("video.overlay_lower_third", next))
            }
            "pro:export" => Some(self.mcp.studio_export_bundle().map(|v| {
                let path = v["exported"].as_str().unwrap_or("studio-export.json");
                self.status = format!("Studio bundle exported to {path}.");
            })),
            _ => None,
        }
    }
}

#[cfg(test)]
mod pro_workspace_tests {
    use super::*;

    #[test]
    fn mixer_loudness_controls_preserve_other_filters_and_render_readings() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("mixer-loudness");
        external_settings_set(&[("audio.source_filters_json", r#"{"track:2":{"gain_db":-3,"loudness_channel_positions":[{"azimuth_degrees":-90,"elevation_degrees":0},{"azimuth_degrees":90,"elevation_degrees":0}],"loudness_render_context":{"loudspeaker_configuration":"2+5+0","rendering_algorithm":"rendered PCM"}},"desktop":{"gain_db":2}}"#)]);
        let mut app = App::new(start(true));
        for action in ["2", "enabled", "target_lufs:+", "ceiling_dbtp:-", "response_ms:-", "bypass"] {
            app.handle_pro_studio_action(&format!("pro:loudness:{action}")).unwrap().unwrap();
        }
        let settings = app.source_filter_document().unwrap();
        assert_eq!(settings["desktop"]["gain_db"], 2);
        let mic = &settings["track:2"];
        assert_eq!(mic["gain_db"], -3);
        assert_eq!(mic["loudness_enabled"], true);
        assert_eq!(mic["loudness_target_lufs"], -22.5);
        assert_eq!(mic["loudness_ceiling_dbtp"], -1.1);
        assert_eq!(mic["loudness_response_ms"], 350.0);
        assert_eq!(mic["loudness_bypass"], true);
        assert_eq!(mic["loudness_channel_positions"].as_array().unwrap().len(), 2);
        assert_eq!(mic["loudness_render_context"]["loudspeaker_configuration"], "2+5+0");
        let mut canvas = Canvas::new_scaled(720, 236, 1.0);
        let tracks = [(1, false, 0.0), (2, false, -3.0)];
        let reading = crate::planner::LiveLoudnessReading {
            target_lufs: -22.5,
            input_lufs: Some(-30.0),
            output_lufs: Some(-22.5),
            render_context: Some(crate::planner::LiveLoudnessRenderContext {
                loudspeaker_configuration: "2+5+0".into(),
                rendering_algorithm: "rendered PCM".into(),
            }),
            ..Default::default()
        };
        let meters = std::collections::BTreeMap::from([(2, reading)]);
        for x in [0, 360] {
            app.draw_pro_audio_mixer_dock(&mut canvas, x, 0, 352, 236, 2, &tracks, &Default::default(), &meters);
            app.loudness_action("done").unwrap();
        }
        assert!(app.hits.iter().any(|h| h.action == "pro:loudness:enabled"));
        assert!(app.hits.iter().any(|h| h.action == "pro:loudness:2"));
        assert!(app.hits.iter().any(|h| h.action == "cfg:open_audio"));
        ui_tests::assert_clean_hit_geometry(&app, 720, 236, "loudness controls and meters");
        if let Some(path) = std::env::var_os("DISC_MIXER_SNAPSHOT") {
            fs::write(path, disc_library::snapshot_png::encode(720, 236, canvas.data(), &[])).unwrap();
        }
    }

    /// Write the shared `studio.json` the way the CLI does, without touching
    /// the running application's settings snapshot.
    fn external_settings_set(pairs: &[(&str, &str)]) {
        for (key, value) in pairs {
            crate::engine_cli::settings_command(&[
                "--settings-set".to_owned(),
                format!("{key}={value}"),
            ])
            .unwrap();
        }
    }

    /// Wait for the UI poll interval and let the application notice the
    /// document change.
    fn poll_after_external_write(app: &mut App) {
        thread::sleep(STUDIO_SETTINGS_CHECK_INTERVAL + Duration::from_millis(60));
        app.poll();
    }

    /// The Professional Mode dock must follow `studio.json` writes made
    /// outside this process: a CLI or `--serve` switch of the active
    /// collection, a changed collections folder, and a deletion. A
    /// same-second overwrite must be noticed too, so the change signal cannot
    /// rely on the file timestamp alone.
    #[test]
    fn pro_dock_collection_state_follows_external_studio_json_writes() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("pro-dock-external-writes");
        let first_dir = data.path.join("collections-one");
        let second_dir = data.path.join("collections-two");
        fs::create_dir_all(&first_dir).unwrap();
        fs::create_dir_all(&second_dir).unwrap();
        crate::scene_collections::create(&first_dir, "Alpha").unwrap();
        crate::scene_collections::create(&first_dir, "Beta").unwrap();
        crate::scene_collections::create(&second_dir, "Gamma").unwrap();
        crate::scene_collections::create(&second_dir, "Delta").unwrap();
        external_settings_set(&[
            ("scene_collections.directory", &first_dir.display().to_string()),
            ("scene_collections.active_collection", "Alpha"),
        ]);

        let mut app = App::new(start(true));
        app.poll();
        app.pro_collections_refresh();
        assert_eq!(
            app.pro_collections_cache,
            vec!["Alpha".to_owned(), "Beta".to_owned()],
            "the dock must list the collections in the configured folder"
        );
        assert_eq!(app.pro_active_collection().as_deref(), Some("Alpha"));

        // A CLI or `--serve` switch of the active collection writes the
        // document outside this process. The dock must follow it.
        external_settings_set(&[("scene_collections.active_collection", "Beta")]);
        assert_eq!(
            app.studio_settings
                .get_text("scene_collections.active_collection")
                .unwrap(),
            "Alpha",
            "the in-process snapshot must still hold the value from before the write"
        );
        poll_after_external_write(&mut app);
        assert_eq!(
            app.studio_settings
                .get_text("scene_collections.active_collection")
                .unwrap(),
            "Beta",
            "an external switch must reach the settings snapshot"
        );
        app.pro_collections_refresh();
        assert_eq!(
            app.pro_active_collection().as_deref(),
            Some("Beta"),
            "the dock label must follow an external switch"
        );

        // A changed collections folder moves the dock to the new folder.
        external_settings_set(&[
            ("scene_collections.directory", &second_dir.display().to_string()),
            ("scene_collections.active_collection", "Gamma"),
        ]);
        poll_after_external_write(&mut app);
        app.pro_collections_refresh();
        assert_eq!(
            app.pro_collections_cache,
            vec!["Delta".to_owned(), "Gamma".to_owned()],
            "the dock must list the collections of the externally changed folder"
        );
        assert_eq!(app.pro_active_collection().as_deref(), Some("Gamma"));

        // A same-second overwrite with an unchanged length and an unchanged
        // timestamp must still be noticed.
        let document = crate::queue::home().join("studio.json");
        let before = fs::metadata(&document).unwrap();
        let before_len = before.len();
        let before_modified = before.modified().unwrap();
        external_settings_set(&[("scene_collections.active_collection", "Delta")]);
        let after = fs::metadata(&document).unwrap();
        assert_eq!(
            after.len(),
            before_len,
            "the overwrite must keep the document length"
        );
        fs::File::options()
            .write(true)
            .open(&document)
            .unwrap()
            .set_times(
                std::fs::FileTimes::new()
                    .set_modified(before_modified),
            )
            .unwrap();
        let restored = fs::metadata(&document).unwrap();
        assert_eq!(
            restored.modified().unwrap(),
            before_modified,
            "the overwrite must carry the previous timestamp"
        );
        poll_after_external_write(&mut app);
        assert_eq!(
            app.studio_settings
                .get_text("scene_collections.active_collection")
                .unwrap(),
            "Delta",
            "a same-second overwrite must reach the settings snapshot"
        );
        app.pro_collections_refresh();
        assert_eq!(app.pro_active_collection().as_deref(), Some("Delta"));

        // A deleted document leaves no saved settings behind.
        fs::remove_file(&document).unwrap();
        poll_after_external_write(&mut app);
        assert_eq!(
            app.studio_settings
                .get_text("scene_collections.active_collection")
                .unwrap(),
            "",
            "a deleted document must empty the settings snapshot"
        );
        app.pro_collections_refresh();
        assert!(
            app.pro_collections_cache.is_empty(),
            "a deleted document must leave the dock without collections"
        );
        assert_eq!(app.pro_active_collection(), None);
    }

    /// In-process `studio.json` reloads after `pro:collection_next` and
    /// Operations-tab `scene_collections` actions must update
    /// `studio_settings_stamp` and preserve live `compute_devices()`, so the
    /// next poll does not perform a redundant disk reload or drop live device
    /// inventory.
    #[test]
    fn in_process_studio_settings_reloads_sync_stamp_and_preserve_compute_devices() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("in-process-stamp-sync");
        let dir = data.path.join("collections");
        fs::create_dir_all(&dir).unwrap();
        crate::scene_collections::create(&dir, "Alpha").unwrap();
        crate::scene_collections::create(&dir, "Beta").unwrap();
        external_settings_set(&[
            ("capture.mode", "professional"),
            ("scene_collections.directory", &dir.display().to_string()),
            ("scene_collections.active_collection", "Alpha"),
        ]);

        let mut app = App::new(start(true));
        let devices = vec![crate::settings_registry::ComputeDevice {
            id: "cpu".to_owned(),
            name: "Multicore CPU".to_owned(),
            backend: "cpu".to_owned(),
            available: true,
        }];
        app.studio_settings.set_compute_devices(devices.clone());
        let before_stamp = app.studio_settings_stamp.clone();

        // 1. Switching via the Pro dock updates studio.json and reloads in-process.
        app.action("pro:collection_next").unwrap();
        assert_eq!(
            app.studio_settings
                .get_text("scene_collections.active_collection")
                .unwrap(),
            "Beta"
        );
        let after_pro_stamp = crate::engine_cli::StudioSettingsStamp::current();
        assert!(before_stamp.as_ref() != Some(&after_pro_stamp));
        assert!(
            app.studio_settings_stamp.as_ref() == Some(&after_pro_stamp),
            "pro:collection_next must advance studio_settings_stamp to match disk"
        );
        assert!(
            !app.refresh_studio_settings_from_disk(),
            "next poll after pro:collection_next must not perform a redundant reload"
        );
        assert_eq!(
            app.studio_settings.compute_devices(),
            devices,
            "pro:collection_next reload must preserve live compute_devices"
        );

        // 2. Switching via the Operations tab `scene_collections` action also
        // updates studio_settings_stamp and preserves compute_devices.
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:scene_collections").unwrap();
        app.action("op:action:switch").unwrap();
        app.action("op:field:collection").unwrap();
        app.input("Alpha");
        app.action("op:execute").unwrap();
        for _ in 0..400 {
            app.draw(&mut canvas);
            if !app.operation.running {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(!app.operation.running, "scene_collections switch timed out");
        assert_eq!(
            app.studio_settings
                .get_text("scene_collections.active_collection")
                .unwrap(),
            "Alpha"
        );
        let after_op_stamp = crate::engine_cli::StudioSettingsStamp::current();
        assert!(after_pro_stamp != after_op_stamp);
        assert!(
            app.studio_settings_stamp.as_ref() == Some(&after_op_stamp),
            "Operations tab scene_collections reload must update studio_settings_stamp"
        );
        assert!(
            !app.refresh_studio_settings_from_disk(),
            "next poll after Operations tab scene_collections must not redundantly reload"
        );
        assert_eq!(
            app.studio_settings.compute_devices(),
            devices,
            "Operations tab scene_collections reload must preserve live compute_devices"
        );
    }

    #[test]
    fn pro_audio_mixer_dock_wires_balance_pan_law_mono_and_sync_offset_controls() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("pro-mixer-balance-sync-gui");
        external_settings_set(&[("capture.mode", "professional")]);
        let mut app = App::new(start(true));
        app.poll();
        app.tab = 1;
        let mut canvas = Canvas::new(1280, 760);
        app.draw(&mut canvas);

        // Verify the mixer dock controls render and dispatch cleanly into the real Bridge backend.
        app.action("pro:bal_r:1").unwrap();
        app.action("pro:bal_r:1").unwrap();
        app.action("pro:pan_law:1").unwrap();
        app.action("pro:mono:1").unwrap();
        app.action("pro:sync_up:1").unwrap();
        app.action("pro:sync_up:1").unwrap();
        let snap = app.mcp.studio_audio_balance_snapshot();
        let t1 = snap.get(&1).expect("track 1 state present");
        assert!((t1.balance - 0.2).abs() < 1e-6, "balance={}", t1.balance);
        assert_eq!(
            t1.pan_law,
            disc_library::studio_audio_mixer::PanLaw::ConstantPower
        );
        assert!(t1.mono_downmix);
        assert!((t1.sync_offset_ms - 20.0).abs() < 1e-6);

        // Negative sync offset and recenter controls work cleanly.
        app.action("pro:sync_zero:1").unwrap();
        app.action("pro:sync_dn:1").unwrap();
        app.action("pro:bal_c:1").unwrap();
        app.action("pro:mono:1").unwrap();
        let snap2 = app.mcp.studio_audio_balance_snapshot();
        let t1_after = snap2.get(&1).expect("track 1 state present");
        assert!((t1_after.balance - 0.0).abs() < 1e-6);
        assert!(!t1_after.mono_downmix);
        assert!((t1_after.sync_offset_ms - (-10.0)).abs() < 1e-6);

        // Redrawing after runtime mutations stays clean without panics or overflow.
        app.draw(&mut canvas);
    }
}
