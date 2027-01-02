// The Settings tab: Live Config moved off the main page into its own tab.
// Houses Settings overview (studio.json read/edit/validate/persist) plus complete
// Broadcast & Output, Audio & Video, NLE & Color, Disc/Tape/Compute and Studio JSON
// editors in one cohesive pro studio design language (zero blocky pill buttons).
// Included inside ui.rs.
struct EncoderSelection {
    requested: String,
    prior: String,
    inventory: Receiver<Vec<crate::settings_registry::ComputeDevice>>,
}

impl App {
    // Only the UI thread commits a selection. A slow or disconnected device
    // cannot hold a redraw, or overwrite a newer choice when it responds.
    fn finish_encoder_selection(&mut self) {
        let Some(pending) = &self.encoder_selection else { return };
        let inventory = match pending.inventory.try_recv() {
            Ok(inventory) => inventory,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.status = "Encoder device discovery failed".into();
                self.encoder_selection = None;
                return;
            }
        };
        let pending = self.encoder_selection.take().unwrap();
        if self.studio_settings.get_text("enc.device").ok().as_ref() != Some(&pending.prior) {
            return;
        }
        if let Err(error) = self.apply_studio_setting_with_inventory(
            "enc.device", &pending.requested, Some(inventory)
        ) {
            self.status = error;
        }
    }

    fn start_settings_accelerator_probe(&mut self) {
        // Never spawn a contending NPU/HTP hardware probe while a local job
        // is actively rendering on the accelerator.
        if self.jobs.iter().any(|j| j.active()) {
            return;
        }
        let requested = &self.edit.extra.accelerator;
        if requested == "cpu" {
            return;
        }
        let compute = disc_os_ffi::compute::probe_snapshot();
        let memory = disc_os_ffi::accel::accelerator_snapshot();
        if memory.age.is_none_or(|age| age.as_secs() >= 2) && !memory.refreshing {
            let _ = disc_os_ffi::accel::request_accelerator_refresh();
        }
        if requested != "dsp"
            && !compute.refreshing
            && compute.age.is_none_or(|age| age.as_secs() >= 30)
        {
            let _ = disc_os_ffi::compute::request_probe_refresh();
        }
        if matches!(requested.as_str(), "auto" | "dsp")
            && self.accel_probe_started.insert(requested.clone())
        {
            if std::thread::Builder::new()
                .spawn(crate::accelerator::refresh_signal)
                .is_err()
            {
                self.accel_probe_started.remove(requested);
            }
        }
    }

    fn sync_transition_selection(&mut self) {
        use crate::capture_studio_widgets::{ProductMode, SceneTransition};
        if self.capture_studio.mode() == ProductMode::Professional {
            if let Ok(kind) = self.studio_settings.get_text("video.transition_kind") {
                if let Some(kind) = SceneTransition::parse(&kind) {
                    if let Err(error) = self.capture_studio.set_transition(kind) {
                        self.status = error.to_string();
                    }
                }
            }
        }
    }

    fn scene_options(&self) -> Option<&(String, serde_json::Value)> {
        self.transition_scope.as_ref().filter(|_| self.settings_tab == 6 && self.page == Page::Settings)
    }

    fn editor_value(&self, key: &str) -> R<crate::settings_registry::SettingValue> {
        if let (Some((_, options)), Some(field)) = (self.scene_options(), key.strip_prefix("video.transition_")) {
            if let Some(value) = options.get(field) {
                let descriptor = self.studio_settings.descriptor(key).ok_or("Unknown transition parameter")?;
                return crate::settings_registry::SettingValue::from_json(value, descriptor.kind).map_err(|e| e.to_string());
            }
        }
        self.studio_settings.get(key).map_err(|e| e.to_string())
    }

    fn save_scene_options(&mut self, values: serde_json::Value) -> R<()> {
        let (scene, _) = self.scene_options().ok_or("Choose a destination scene")?;
        let scene = scene.clone();
        let options = (values != serde_json::json!({})).then(|| values.clone());
        self.mcp.studio_transition_override(&scene, options)?;
        self.status = format!("Transition settings saved for {scene}.");
        self.transition_scope = Some((scene, values));
        Ok(())
    }

    fn transition_controls(&mut self, action: &str) -> R<()> {
        self.commit_studio_json_edit()?;
        if action == "cfg:transitions" {
            self.page = Page::Settings;
            self.settings_tab = 6;
            self.settings_page = 0;
            self.transition_scope = None;
        } else if action == "cfg:transition_global" {
            self.transition_scope = None;
        } else if action == "cfg:transition_scene" {
            let (scenes, _, _) = self.mcp.studio_scenes_snapshot()?;
            let name = scenes.get(self.pro_preview_scene).ok_or("Cue a scene in Preview")?.0.clone();
            let options = self.mcp.studio_transition_options(&name)?.unwrap_or_else(|| serde_json::json!({}));
            self.transition_scope = Some((name, options));
        } else if action == "cfg:transition_inherit" {
            self.save_scene_options(serde_json::json!({}))?;
        } else if action == "cfg:transition_auto" {
            let mut updated = self.studio_settings.clone();
            updated.set_user("video.transition_kind", crate::settings_registry::SettingValue::Text("fade".into()))
                .map_err(|e| e.to_string())?;
            updated.clear_user_override("video.transition_duration_ms");
            crate::engine_cli::save_runtime_settings(&updated)?;
            self.studio_settings = updated;
            self.sync_transition_selection();
            self.status = "Automatic fade restored.".into();
        } else if let Some(field) = action.strip_prefix("cfg:transition_file:") {
            let title = if field == "luma_path" { "Choose a luma image" } else { "Choose a stinger video" };
            if let Some(path) = crate::native::pick(self.win, false, title) {
                self.apply_studio_json_setting(&format!("video.transition_{field}"), &path.to_string_lossy())?;
            }
        }
        Ok(())
    }

    fn settings_category_keys(&self, tab: usize) -> Vec<crate::settings_registry::SettingView> {
        if tab == 6 {
            let mut views = self.studio_settings.describe();
            views.retain(|view| view.key.starts_with("video.transition_"));
            // Keep source pickers with the timing controls even on short displays.
            let order = [
                "kind", "duration_ms", "direction", "color", "softness_px", "luma_path",
                "invert", "stinger_path", "matte", "point_ms", "media_fade_in_ms",
                "media_fade_out_ms", "audio", "audio_shape", "audio_fade_out_ms", "audio_fade_in_ms",
            ];
            views.sort_by_key(|view| {
                let field = view.key.trim_start_matches("video.transition_");
                order.iter().position(|&name| name == field).unwrap_or(order.len())
            });
            for view in &mut views {
                if let Some((_, options)) = self.scene_options() {
                    let field = view.key.trim_start_matches("video.transition_");
                    if let Some(value) = options.get(field) {
                        if let Ok(parsed) = crate::settings_registry::SettingValue::from_json(value, view.kind) {
                            view.value = parsed;
                            view.origin = crate::settings_registry::Origin::UserOverride;
                        }
                    } else {
                        view.origin = crate::settings_registry::Origin::BuiltInDefault;
                    }
                }
            }
            return views;
        }
        let filter = self.settings_search.trim().to_ascii_lowercase();
        let cat = match tab {
            1 => Some("broadcast_output"),
            2 => Some("audio_video"),
            3 => Some("nle_color"),
            4 => Some("disc_tape_compute"),
            _ => None,
        };
        let mut items: Vec<_> = self
            .studio_settings
            .describe()
            .into_iter()
            .filter(|v| {
                if let Some(target_cat) = cat {
                    if crate::settings_registry::setting_category(v.key) != target_cat {
                        return false;
                    }
                }
                if !filter.is_empty() {
                    return v.key.to_ascii_lowercase().contains(&filter)
                        || v.label.to_ascii_lowercase().contains(&filter);
                }
                true
            })
            .collect();
        // Prioritize primary human-facing controls at the top of each category.
        items.sort_by_key(|v| match tab {
            1 => {
                if v.key.starts_with("output.") { 0 }
                else if v.key.starts_with("stream.") { 1 }
                else if v.key.starts_with("studio.") || v.key.starts_with("pro.") || v.key.starts_with("capture.") { 2 }
                else if v.key.starts_with("hotkeys.")
                    || v.key.starts_with("automation.")
                    || v.key.starts_with("midi.")
                {
                    3
                }
                else if v.key == crate::settings_registry::MODE_KEY { 4 }
                else { 5 }
            }
            2 => {
                if v.key.starts_with("video.") { 0 } else { 1 }
            }
            3 => {
                if v.key.starts_with("nle.") { 0 } else { 1 }
            }
            4 => {
                if v.key.starts_with("disc.") { 0 }
                else if v.key.starts_with("upscale.") { 1 }
                else if v.key.starts_with("enc.") { 2 }
                else if v.key.starts_with("compute.") || v.key.starts_with("accelerator") { 3 }
                else if v.key.starts_with("vhs.") { 4 }
                else { 5 }
            }
            _ => 0,
        });
        items
    }

    fn sync_unified_picture_settings(&mut self) {
        use crate::settings_registry::{Origin, SettingValue};
        let extra = crate::overrides::load_extra_settings();
        let sync_text = |reg: &mut crate::settings_registry::SettingsRegistry,
                         key: &str,
                         val: &str,
                         default: &str| {
            if val == default {
                reg.clear_user_override(key);
            } else {
                let _ = reg.set_user(key, SettingValue::Text(val.to_owned()));
            }
        };
        sync_text(&mut self.studio_settings, "accelerator", &extra.accelerator, "auto");
        if extra.accelerator_tile == 256 {
            self.studio_settings.clear_user_override("accelerator_tile");
        } else if let Ok(v) = i128::try_from(extra.accelerator_tile) {
            let _ = self.studio_settings.set_user("accelerator_tile", SettingValue::Int(v));
        }
        if extra.accelerator_halo == 16 {
            self.studio_settings.clear_user_override("accelerator_halo");
        } else if let Ok(v) = i128::try_from(extra.accelerator_halo) {
            let _ = self.studio_settings.set_user("accelerator_halo", SettingValue::Int(v));
        }
        if (extra.accelerator_budget_ms - 16.667).abs() <= 1e-6 {
            self.studio_settings.clear_user_override("accelerator_budget_ms");
        } else {
            let _ = self.studio_settings.set_user(
                "accelerator_budget_ms",
                SettingValue::Float(extra.accelerator_budget_ms),
            );
        }
        sync_text(
            &mut self.studio_settings,
            "denoise_grain.mode",
            &extra.denoise_grain_mode,
            "off",
        );
        sync_text(
            &mut self.studio_settings,
            "media_recovery.folders",
            &extra.recovery_folders,
            "",
        );
        if extra.recovery_search_depth == crate::moved_media::DEFAULT_SEARCH_DEPTH {
            self.studio_settings
                .clear_user_override("media_recovery.search_depth");
        } else if let Ok(v) = i128::try_from(extra.recovery_search_depth) {
            let _ = self
                .studio_settings
                .set_user("media_recovery.search_depth", SettingValue::Int(v));
        }
        if extra.recovery_verify_digest {
            self.studio_settings
                .clear_user_override("media_recovery.verify_digest");
        } else {
            let _ = self
                .studio_settings
                .set_user("media_recovery.verify_digest", SettingValue::Bool(false));
        }
        if extra.recovery_max_matches == crate::moved_media::DEFAULT_MAX_MATCHES {
            self.studio_settings
                .clear_user_override("media_recovery.max_matches");
        } else if let Ok(v) = i128::try_from(extra.recovery_max_matches) {
            let _ = self
                .studio_settings
                .set_user("media_recovery.max_matches", SettingValue::Int(v));
        }
        if extra.recovery_workers == 0 {
            self.studio_settings
                .clear_user_override("media_recovery.workers");
        } else {
            let _ = self.studio_settings.set_user(
                "media_recovery.workers",
                SettingValue::Int(i128::from(extra.recovery_workers)),
            );
        }
        for target in [&mut self.edit.extra, &mut self.cfg.extra] {
            target.recovery_folders = extra.recovery_folders.clone();
            target.recovery_search_depth = extra.recovery_search_depth;
            target.recovery_verify_digest = extra.recovery_verify_digest;
            target.recovery_max_matches = extra.recovery_max_matches;
            target.recovery_workers = extra.recovery_workers;
        }
        self.studio_settings
            .clear_layer(Origin::CliOrServeSession, "accelerator");
        if let Some((_, cli_val)) = crate::overrides::get_cli_override("accelerator") {
            let _ = self
                .studio_settings
                .set_session("accelerator", SettingValue::Text(cli_val));
        }
    }

    fn persist_and_apply_unified_accelerator_setting(&mut self, key: &str, value: &str) -> R<()> {
        let adv_key = format!("adv.{key}");
        crate::overrides::save_accelerator_setting(&adv_key, value)?;
        if key == "accelerator" {
            crate::overrides::remove_cli_override("accelerator");
            self.studio_settings.clear_layer(
                crate::settings_registry::Origin::CliOrServeSession,
                "accelerator",
            );
        }
        let persisted = crate::overrides::load_extra_settings();
        crate::accelerator::configure_from_settings(
            &persisted.accelerator,
            persisted.accelerator_tile,
            persisted.accelerator_halo,
            persisted.accelerator_budget_ms,
        )?;
        for target in [&mut self.edit.extra, &mut self.cfg.extra] {
            target.accelerator = persisted.accelerator.clone();
            target.accelerator_tile = persisted.accelerator_tile;
            target.accelerator_halo = persisted.accelerator_halo;
            target.accelerator_budget_ms = persisted.accelerator_budget_ms;
            target.clear_invalid_policy_row(&adv_key);
        }
        Ok(())
    }

    fn persist_and_apply_unified_recovery_setting(&mut self, key: &str, value: &str) -> R<()> {
        let adv_key = format!("adv.{}", key.replace('.', "_"));
        crate::overrides::save_accelerator_setting(&adv_key, value)?;
        let persisted = crate::overrides::load_extra_settings();
        for target in [&mut self.edit.extra, &mut self.cfg.extra] {
            target.recovery_folders = persisted.recovery_folders.clone();
            target.recovery_search_depth = persisted.recovery_search_depth;
            target.recovery_verify_digest = persisted.recovery_verify_digest;
            target.recovery_max_matches = persisted.recovery_max_matches;
            target.recovery_workers = persisted.recovery_workers;
        }
        Ok(())
    }

    fn apply_studio_json_setting(&mut self, key: &str, raw: &str) -> R<()> {
        self.apply_studio_setting_with_inventory(key, raw, None)
    }

    fn apply_studio_setting_with_inventory(
        &mut self,
        key: &str,
        raw: &str,
        inventory: Option<Vec<crate::settings_registry::ComputeDevice>>,
    ) -> R<()> {
        if self.locked("apply") {
            return Err("Settings unlock when all jobs finish or stop.".into());
        }
        let descriptor = self
            .studio_settings
            .descriptor(key)
            .ok_or_else(|| format!("Unknown setting {key:?}"))?
            .clone();
        let parsed = crate::settings_registry::parse_text_value(descriptor.kind, raw)?;
        if parsed.as_float().is_some_and(|n| !n.is_finite()) {
            return Err(format!("{key} requires a finite number"));
        }
        if let (Some((_, options)), Some(field)) = (self.scene_options(), key.strip_prefix("video.transition_")) {
            let mut updated = options.clone();
            updated[field] = parsed.to_json();
            return self.save_scene_options(updated);
        }
        if matches!(
            key,
            "accelerator" | "accelerator_tile" | "accelerator_halo" | "accelerator_budget_ms"
        ) {
            let mut probe = self.studio_settings.clone();
            probe.set_user(key, parsed.clone()).map_err(|e| e.to_string())?;
            let text_val = match &parsed {
                crate::settings_registry::SettingValue::Text(s) => s.trim().to_owned(),
                crate::settings_registry::SettingValue::Int(n) => n.to_string(),
                crate::settings_registry::SettingValue::Float(f) => f.to_string(),
                crate::settings_registry::SettingValue::Bool(b) => b.to_string(),
            };
            self.persist_and_apply_unified_accelerator_setting(key, &text_val)?;
            self.studio_settings = probe;
            self.sync_unified_picture_settings();
            self.refresh_settings_validation();
            self.status = format!("Setting updated: {key} = {raw}");
            return Ok(());
        }
        if key == "denoise_grain.mode" {
            let mut probe = self.studio_settings.clone();
            probe.set_user(key, parsed.clone()).map_err(|e| e.to_string())?;
            let mode = parsed
                .as_text()
                .ok_or_else(|| "Expected grain mode".to_owned())?;
            crate::overrides::save_grain_mode(mode)?;
            for target in [&mut self.edit.extra, &mut self.cfg.extra] {
                target.denoise_grain_mode = mode.to_owned();
                target.clear_invalid_policy_row("adv.denoise_grain_mode");
            }
            self.studio_settings = probe;
            self.sync_unified_picture_settings();
            self.refresh_settings_validation();
            self.status = format!("Setting updated: {key} = {raw}");
            return Ok(());
        }
        if matches!(
            key,
            "media_recovery.folders"
                | "media_recovery.search_depth"
                | "media_recovery.verify_digest"
                | "media_recovery.max_matches"
                | "media_recovery.workers"
        ) {
            let mut probe = self.studio_settings.clone();
            probe.set_user(key, parsed.clone()).map_err(|e| e.to_string())?;
            let text_val = match &parsed {
                crate::settings_registry::SettingValue::Text(s) => s.trim().to_owned(),
                crate::settings_registry::SettingValue::Int(n) => n.to_string(),
                crate::settings_registry::SettingValue::Float(f) => f.to_string(),
                crate::settings_registry::SettingValue::Bool(b) => b.to_string(),
            };
            self.persist_and_apply_unified_recovery_setting(key, &text_val)?;
            self.studio_settings = probe;
            self.sync_unified_picture_settings();
            self.refresh_settings_validation();
            self.status = format!("Setting updated: {key} = {raw}");
            return Ok(());
        }
        let changing_encode_device = key == "enc.device";
        let changing_target_height = key == "enc.target_height";
        let changing_camera = key.starts_with("output.virtual_camera_");
        let changing_remote = key.starts_with("studio.remote_");
        let previous_settings = (changing_camera || changing_remote).then(|| self.studio_settings.clone());
        let previous_status = (changing_camera || changing_remote).then(|| self.status.clone());
        if key == crate::settings_registry::MODE_KEY {
            let mode = parsed
                .as_text()
                .and_then(crate::settings_registry::Mode::parse)
                .ok_or_else(|| "Mode must be standard or professional".to_owned())?;
            self.studio_settings.set_mode(mode);
            self.edit.extra.capture_mode = mode.key().to_owned();
        } else if crate::capture_select::is_capture_setting_key(key) {
            let updated = if self.cap_displays.is_empty() {
                crate::capture_select::apply_capture_updates_live(
                    &self.studio_settings,
                    &[(key, raw)],
                    crate::settings_registry::Origin::UserOverride,
                )?
            } else {
                crate::capture_select::apply_capture_updates_with_desktop(
                    &self.studio_settings,
                    &[(key, raw)],
                    crate::settings_registry::Origin::UserOverride,
                    &self.cap_displays,
                    &self.cap_windows,
                )?
            };
            self.studio_settings = updated;
        } else {
            if key == "pipeline.steps" {
                crate::planner::pipeline_steps(Some(raw))?;
            }
            if crate::settings_registry::OPERATIONS.iter().any(|op| op.0 == key) {
                crate::engine_cli::validate_operation_defaults(key, raw)?;
            }
            crate::engine_cli::validate_dotted_operation_setting(key, &parsed)?;
            if changing_encode_device {
                if let Some(devices) = inventory {
                    self.studio_settings.set_compute_devices(devices);
                } else if !matches!(raw, "cpu" | "auto")
                    && crate::settings_registry::is_valid_compute_device_id(raw)
                {
                    if self.encoder_selection.is_some() {
                        return Err("Encoder device discovery is already running".into());
                    }
                    let prior = self.studio_settings.get_text(key).map_err(|err| err.to_string())?;
                    let (sender, receiver) = std::sync::mpsc::channel();
                    let requested = raw.to_owned();
                    std::thread::Builder::new().spawn(move || {
                        let devices = crate::engine_cli::compute_device_inventory_for(&requested);
                        let _ = sender.send(devices);
                    }).map_err(|err| format!("Encoder discovery could not start: {err}"))?;
                    self.encoder_selection = Some(EncoderSelection {
                        requested: raw.to_owned(), prior, inventory: receiver,
                    });
                    self.status = "Checking encoder device availability".into();
                    return Ok(());
                } else {
                    self.encoder_selection = None;
                }
            }
            if changing_camera {
                let mut candidate = self.studio_settings.clone();
                candidate
                    .set_user(key, parsed)
                    .map_err(|e| e.to_string())?;
                self.mcp.validate_camera_settings(&candidate)?;
                self.studio_settings = candidate;
            } else {
                let set_res = self
                    .studio_settings
                    .set_user(key, parsed)
                    .map_err(|e| e.to_string());
                if changing_encode_device {
                    self.studio_settings.clear_compute_devices();
                }
                set_res?;
            }
        }
        let encode_device = changing_encode_device
            .then(|| self.studio_settings.get_text("enc.device").ok())
            .flatten();
        let target_height = changing_target_height
            .then(|| {
                self.studio_settings
                    .get_int("enc.target_height")
                    .ok()
                    .and_then(|v| u32::try_from(v).ok())
            })
            .flatten();
        if let Err(err) = crate::engine_cli::save_runtime_settings_with_sync(
            &self.studio_settings,
            encode_device.as_deref(),
            target_height,
        ) {
            if let Some(prev) = previous_settings {
                self.studio_settings = prev;
            }
            return Err(err);
        }
        if key == "video.transition_kind" { self.sync_transition_selection(); }
        if key == "streaming_outputs" {
            if let Ok(raw) = self.studio_settings.get_text("streaming_outputs") {
                let _ = crate::engine_cli::prune_streaming_outputs_secrets_for_text(&raw);
            }
        } else if key == "library.credits.sources_json" {
            if let Ok(raw) = self.studio_settings.get_text("library.credits.sources_json") {
                let _ = crate::engine_cli::prune_metadata_credentials_for_sources_json(&raw);
            }
        }
        if let Some(device) = encode_device {
            self.edit.device = device.clone();
            self.cfg.device = device;
            self.connect();
        }
        if let Some(height) = target_height {
            self.edit.height = height;
            self.cfg.height = height;
            if !self.lib.convert_lossless {
                self.lib.convert_height = height;
            }
        }
        if key == "disc.movie_folder" {
            if let Ok(folder) = self.studio_settings.get_text("disc.movie_folder") {
                let trimmed = folder.trim().to_owned();
                if self.cfg == self.edit {
                    self.cfg.dest = trimmed.clone();
                }
                self.edit.dest = trimmed;
            }
        }
        if key == "upscale.mode" {
            if let Ok(mode) = self.studio_settings.get_text("upscale.mode") {
                let norm = mode.trim().to_ascii_lowercase();
                if matches!(norm.as_str(), "auto" | "fast" | "temporal_ai" | "deep_ai") {
                    self.edit.extra.upscale_mode = norm.clone();
                    if self.cfg.extra.upscale_mode != norm {
                        let _ = save(&home().join("settings"), &self.edit.data());
                        self.cfg.extra.upscale_mode = norm;
                    }
                }
            }
        }
        if crate::capture_select::is_capture_setting_key(key) {
            self.load_cap_selection();
        }
        if key == "memory_budget.mode" {
            crate::overrides::remove_cli_override("memory_budget_mode");
        }
        if key == "compute.parallel_encodes" {
            crate::overrides::remove_cli_override("parallel_encodes");
        }
        if key == "compute.io_chunk_bytes" {
            crate::overrides::remove_cli_override("io_chunk_bytes");
        }
        if key == "stream.max_fanout_frames" {
            crate::overrides::remove_cli_override("stream_max_fanout_frames");
        }
        if key == "stream.max_buffer_frames" {
            crate::overrides::remove_cli_override("stream_max_buffer_frames");
        }
        match key {
            "hardware_decode.enabled" => {
                crate::overrides::remove_cli_override("hardware_decode_enabled");
            }
            "hardware_decode.av1_enabled" => {
                crate::overrides::remove_cli_override("hardware_decode_av1_enabled");
            }
            "hardware_decode.av1_verify_window_frames" => {
                crate::overrides::remove_cli_override("hardware_decode_av1_verify_window_frames");
            }
            "hardware_decode.av1_verify_max_plane_mae" => {
                crate::overrides::remove_cli_override("hardware_decode_av1_verify_max_plane_mae");
            }
            "ui.window_backend" => {
                // The backend is resolved once at startup; drop any CLI force so
                // the persisted choice wins on the next launch.
                crate::overrides::remove_cli_override("window_backend");
            }
            _ => {}
        }
        if key.starts_with("memory_budget.")
            || matches!(key, "compute.parallel_encodes" | "compute.io_chunk_bytes")
        {
            crate::engine_cli::sync_memory_budget_settings()?;
            self.enforce_preview_cache_budget();
        }
        if key.starts_with("preview_viewport.cache_") {
            self.enforce_preview_cache_budget();
        }
        if key == "preview_viewport.decode_chunk_bytes" {
            disc_library::preview_media_io::set_preview_decode_chunk_bytes(
                self.preview_decode_chunk_bytes(),
            );
        }
        if key.starts_with("hardware_decode.") {
            crate::engine_cli::sync_hardware_decode_settings()?;
        }
        if key.starts_with("layout.") || key == "layout_scaling" {
            self.sync_window_scale();
        }
        if key.starts_with("capture.ad_skip_") || key.starts_with("ad_breaks.") {
            self.mcp.studio_update_ad_skip_debounce(&self.studio_settings);
        }
        if key == "ab_compare" || key.starts_with("ab_compare.") {
            self.sync_ab_compare_bool_defaults();
        }
        self.refresh_settings_validation();
        self.status = format!("Setting updated: {key} = {raw}");
        if changing_remote {
            if let Err(error) = self.mcp.sync_remote(&self.studio_settings) {
                if let Some(previous) = previous_settings.as_ref() {
                    self.studio_settings = previous.clone();
                    self.refresh_settings_validation();
                    self.status = previous_status.clone().unwrap_or_default();
                    crate::engine_cli::save_runtime_settings(previous)
                        .map_err(|rollback| format!("{error}. Could not restore settings: {rollback}"))?;
                }
                return Err(error);
            }
            if self.studio_settings.get_bool("studio.remote_enabled").unwrap_or(false) {
                let port = self.studio_settings.get_int("studio.remote_port").unwrap_or_default();
                let max_cmd = self
                    .studio_settings
                    .get_int("studio.remote_max_command_bytes")
                    .unwrap_or(crate::studio_remote::DEFAULT_MAX_COMMAND_BYTES as i64)
                    .max(0) as u64;
                let limit_label = match crate::studio_remote::effective_max_command_bytes(
                    max_cmd,
                    crate::memory_budget::shared_config().mode.is_yolo(),
                ) {
                    Some(bytes) => format!("{bytes} B max"),
                    None => "uncapped".to_owned(),
                };
                self.status = format!(
                    "Studio control at ws://127.0.0.1:{port}/studio · {limit_label} · Bearer key in server.key"
                );
            }
        }
        if changing_camera {
            if let Err(err) = self.mcp.sync_camera() {
                if let Some(prev) = previous_settings {
                    self.studio_settings = prev;
                    let _ = crate::engine_cli::save_runtime_settings_and_encode_device(
                        &self.studio_settings,
                        None,
                    );
                    let _ = self.mcp.sync_camera();
                    self.refresh_settings_validation();
                }
                if let Some(prev_status) = previous_status {
                    self.status = prev_status;
                }
                return Err(err);
            }
        }
        if key.starts_with("hotkeys.") { self.refresh_hotkeys_state(); }
        Ok(())
    }

    fn refresh_settings_validation(&mut self) {
        let findings = self.studio_settings.audit();
        if findings.is_empty() {
            self.settings_validation = format!(
                "Valid · {} keys · {} overrides",
                self.studio_settings.descriptors().len(),
                self.studio_settings.override_count()
            );
        } else {
            self.settings_validation = format!("Invalid · {} findings", findings.len());
        }
    }

    fn commit_studio_json_edit(&mut self) -> R<()> {
        let Some((key, draft)) = self.settings_editing.take() else {
            return Ok(());
        };
        if key == "@search" {
            self.settings_search = draft;
            self.settings_page = 0;
            return Ok(());
        }
        let res = self.apply_studio_json_setting(&key, draft.trim());
        self.all = false;
        res
    }

    fn draw_settings_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.finish_encoder_selection();
        self.start_settings_accelerator_probe();
        let active = self.jobs.iter().filter(|j| j.active()).count();
        let changes = {
            let a = self.cfg.data();
            let b = self.edit.data();
            let left: Vec<_> = a.lines().collect();
            let right: Vec<_> = b.lines().collect();
            left.iter().zip(&right).filter(|(x, y)| x != y).count()
                + left.len().max(right.len())
                - left.len().min(right.len())
        };
        let left = 18;
        let full_w = w - left * 2;

        // Clean integrated Settings header & category strip (no dangling Professional Mode pill).
        let bar_y = 54;
        c.icon(left + 10, bar_y + 15, "controls", CYAN);
        c.txt(left + 28, bar_y + 3, 96, "Settings", 18, true, WHITE);

        let tabs_x = left + 124;
        let tabs_w = (full_w - 446).max(540);
        self.seg_row(
            c,
            tabs_x,
            bar_y + 2,
            tabs_w,
            26,
            &[
                ("cfg:tab:0", "Overview", self.settings_tab == 0),
                ("cfg:tab:1", "Broadcast & Output", self.settings_tab == 1),
                ("cfg:tab:2", "Audio & Video", self.settings_tab == 2),
                ("cfg:tab:3", "NLE & Color", self.settings_tab == 3),
                ("cfg:tab:4", "Disc, Tape & Compute", self.settings_tab == 4),
                ("cfg:tab:5", "All Settings", self.settings_tab == 5),
            ],
        );

        let badge_txt = if active > 0 {
            "Settings locked".into()
        } else if changes > 0 {
            format!("{changes} pending")
        } else {
            "Settings saved".into()
        };
        c.text(
            w - left - 310,
            bar_y + 5,
            152,
            20,
            &badge_txt,
            12,
            true,
            if active > 0 {
                CYAN
            } else if changes > 0 {
                AMBER
            } else {
                MUTED
            },
            2,
        );
        self.btn(
            c,
            w - left - 150,
            bar_y + 2,
            150,
            26,
            "adv:open",
            "Professional Mode",
            if self.adv_open { 2 } else { 0 },
        );

        let top = 90;
        let footer_y = h - 72;
        let ph = (footer_y - 10 - top).max(260);

        if self.settings_tab == 0 {
            // =================================================================
            // TAB 0: OVERVIEW (Core Output, Picture Engine, Automation,
            // Enhancement + studio.json Summary & Quick Edit)
            // =================================================================
            let gap = 12;
            let lw = (full_w - gap) / 2;
            let rx = left + lw + gap;
            let rw = full_w - lw - gap;

            // Left Dock: Output & Picture Engine
            let lb = c.dock_pane(left, top, lw, ph, "OUTPUT & PICTURE ENGINE", "OVERVIEW", CYAN);
            let x = left + 16;
            let sw = lw - 32;

            c.txt(x, lb + 10, sw, "Output", 13, true, SOFT);
            c.txt(x, lb + 30, sw, design::MOVIE_FOLDER, 13, true, WHITE);
            let hot = self.hit(c, x, lb + 50, sw, 38, "dest");
            c.panel(
                x,
                lb + 50,
                sw,
                38,
                4,
                FIELD,
                if hot { CYAN } else { LINE_HI },
            );
            c.icon(x + 18, lb + 69, "folder", CYAN);
            c.txt(
                x + 38,
                lb + 60,
                sw - 68,
                if self.edit.dest.is_empty() {
                    "Choose local or network folder"
                } else {
                    &self.edit.dest
                },
                13,
                false,
                if self.edit.dest.is_empty() { CYAN } else { WHITE },
            );
            c.icon(x + sw - 16, lb + 69, "go", SOFT);

            c.txt(x, lb + 100, 120, design::RESOLUTION, 13, true, WHITE);
            c.txt(x + 96, lb + 101, sw - 96, "Higher resolution stays original", 11, false, MUTED);
            let res_y = lb + 120;
            c.seg_track(x, res_y, sw, 30);
            let res_choices = [("Source", 0), ("1080p", 1080), ("4K", 2160)];
            for (i, (s, n)) in res_choices.iter().enumerate() {
                let sx = x + (i as i32 * sw) / 3;
                let nx = x + ((i as i32 + 1) * sw) / 3;
                self.seg_btn(c, sx, res_y, nx - sx, 30, &format!("size{n}"), s, self.edit.height == *n, i == 0);
            }

            let q = self.edit.quality;
            let text = if self.edit.remote && self.edit.ai != "@paired" {
                "Video quality   ·   Worker controlled".into()
            } else {
                format!(
                    "Video quality   ·   {}   ·   {}",
                    crate::quality::RATE_LABELS[q.rate_id],
                    crate::quality::TEXTURE_LABELS[q.texture_id]
                )
            };
            self.btn(
                c,
                x,
                lb + 162,
                sw,
                30,
                "quality",
                &text,
                if (!self.edit.remote || self.edit.ai == "@paired") && q != Default::default() { 2 } else { 0 },
            );

            c.fill_rect(x, lb + 204, sw, 1, LINE);
            c.txt(x, lb + 214, sw, "Picture accelerator", 13, true, WHITE);
            let requested = self.edit.extra.accelerator.clone();
            let mut choices: Vec<String> = crate::catalog_widgets::accelerator_choices().iter().map(|v| (*v).to_owned()).collect();
            let devices = crate::accelerator::cached_devices();
            for device in &devices {
                if device["available"] == true {
                    if let Some(id) = device["id"].as_str() {
                        if !choices.iter().any(|value| value == id) { choices.push(id.to_owned()); }
                    }
                }
            }
            if !choices.contains(&requested) { choices.push(requested.clone()); }
            let accel_y = lb + 236;
            c.seg_track(x, accel_y, sw, 30);
            let count = crate::catalog_widgets::accelerator_choices().len().max(1) as i32;
            for (i, value) in crate::catalog_widgets::accelerator_choices().iter().enumerate() {
                let label = if *value == "auto" { "Auto".into() } else { value.to_uppercase() };
                let sx = x + (i as i32 * sw) / count;
                let nx = x + ((i as i32 + 1) * sw) / count;
                self.seg_btn(c, sx, accel_y, nx - sx, 30, &format!("accel:{value}"), &label, requested == *value, i == 0);
            }
            let device_index = choices.iter().position(|value| value == &requested).unwrap_or(0);
            self.btn(c, x, lb + 272, 40, 26, "accel:previous", "‹", 0);
            let device_name = devices.iter().find(|device| device["id"] == requested)
                .and_then(|device| device["name"].as_str()).unwrap_or("");
            c.txt(x + 48, lb + 277, sw - 96, &format!("{}  {}  ({}/{})", requested, device_name, device_index + 1, choices.len()), 12, true, WHITE);
            self.btn(c, x + sw - 40, lb + 272, 40, 26, "accel:next", "›", 0);
            let status = crate::studio_viewport::accelerator_status();
            let actual = status
                .get("selected")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown");
            let reason = status
                .pointer("/discovery/error")
                .and_then(|v| v.as_str())
                .or_else(|| status.get("reason").and_then(|v| v.as_str()))
                .unwrap_or("No probe result");
            let busy_reason = active > 0 && reason.contains("probe pending");
            let engine_line = if busy_reason {
                "Current engine: active render".to_owned()
            } else {
                format!("Current engine: {actual}")
            };
            c.txt(x, lb + 306, sw, &engine_line, 12, true, CYAN);
            if let Some((key, value)) = self.edit.extra.invalid_policy_rows.first() {
                c.txt(x, lb + 324, sw, &format!("Invalid saved {key} value {value:?}"), 11, true, AMBER);
            } else if busy_reason {
                c.txt(x, lb + 324, sw, "Accelerator is currently in use by an active job", 11, false, MUTED);
            } else {
                c.txt(x, lb + 324, sw, reason, 11, false, MUTED);
            }

            let controls = [
                ("Tile size", self.edit.extra.accelerator_tile.to_string(), "tile:less", "tile:more"),
                ("Tile halo", self.edit.extra.accelerator_halo.to_string(), "halo:less", "halo:more"),
                ("Frame budget", format!("{} ms", self.edit.extra.accelerator_budget_ms), "budget:less", "budget:more"),
            ];
            for (index, (label, value, less, more)) in controls.iter().enumerate() {
                let y = lb + 350 + index as i32 * 34;
                c.txt(x, y + 6, sw - 216, label, 12, true, WHITE);
                let field = ["tile", "halo", "budget"][index];
                let shown = self
                    .accelerator_editing
                    .as_ref()
                    .filter(|(active, _)| *active == field)
                    .map(|(_, draft)| draft.clone())
                    .unwrap_or_else(|| value.clone());
                let hot = self.hit(c, x + sw - 212, y, 120, 26, &format!("{field}:edit"));
                let editing = self.accelerator_editing.as_ref().is_some_and(|(key, _)| *key == field);
                c.panel(
                    x + sw - 212,
                    y,
                    120,
                    26,
                    4,
                    if editing && self.all { CYAN_DIM } else { FIELD },
                    if hot || editing { CYAN } else { LINE },
                );
                c.txt(x + sw - 204, y + 5, 104, &shown, 12, true, WHITE);
                if editing {
                    self.record_text_caret(
                        c,
                        x + sw - 212,
                        y,
                        120,
                        26,
                        x + sw - 204,
                        y + 5,
                        104,
                        20,
                        &shown,
                        12,
                        true,
                        false,
                    );
                }
                self.btn(c, x + sw - 86, y, 40, 26, less, "−", 0);
                self.btn(c, x + sw - 40, y, 40, 26, more, "+", 0);
            }

            // Right Top Dock: Automation & Enhancement
            let top_rh = 320;
            let rb1 = c.dock_pane(rx, top, rw, top_rh, "AUTOMATION & ENHANCEMENT", "", SOFT);
            let x2 = rx + 16;
            let sw2 = rw - 32;
            c.txt(x2, rb1 + 4, sw2, "Automation", 12, true, SOFT);
            self.toggle(c, x2, rb1 + 18, sw2, "auto", design::AUTO_START_ON_INSERT, self.edit.auto);
            self.toggle(
                c,
                x2,
                rb1 + 48,
                sw2,
                "eject",
                if self.edit.queen { "Eject after saving" } else { design::EJECT_AFTER_READING },
                self.edit.eject,
            );
            self.toggle(c, x2, rb1 + 78, sw2, "hw", "Prefer hardware encoding", self.edit.hw);

            c.fill_rect(x2, rb1 + 111, sw2, 1, LINE);
            c.txt(x2, rb1 + 116, sw2, "Enhancement", 12, true, WHITE);
            let mode = if self.edit.queen {
                3
            } else if self.edit.remote {
                2
            } else {
                self.edit.detail as usize
            };
            let mode_y = rb1 + 132;
            c.seg_track(x2, mode_y, sw2, 26);
            let mode_labels = ["Standard", "Adaptive", "AI worker", "AI DVD"];
            for (i, s) in mode_labels.iter().enumerate() {
                let sx = x2 + (i as i32 * sw2) / 4;
                let nx = x2 + ((i as i32 + 1) * sw2) / 4;
                self.seg_btn(c, sx, mode_y, nx - sx, 26, &format!("mode{i}"), s, mode == i, i == 0);
            }
            c.txt(
                x2,
                rb1 + 161,
                sw2,
                [
                    "Resize without extra sharpening.",
                    "Learn a detail filter from the current film.",
                    "Uses your selected worker in Connections.",
                    "DVD Play / configured AI",
                ][mode],
                11,
                false,
                MUTED,
            );

            c.txt(x2, rb1 + 178, sw2, "Grain handling", 12, true, WHITE);
            let grain_y = rb1 + 194;
            c.seg_track(x2, grain_y, sw2, 26);
            for (i, (value, label)) in [("off", "Off"), ("remove", "Remove"), ("preserve", "Preserve"), ("synthesize", "Synthesize")].iter().enumerate() {
                let sx = x2 + (i as i32 * sw2) / 4;
                let nx = x2 + ((i as i32 + 1) * sw2) / 4;
                self.seg_btn(
                    c,
                    sx,
                    grain_y,
                    nx - sx,
                    26,
                    &format!("grain:{value}"),
                    label,
                    self.edit.extra.denoise_grain_mode == *value,
                    i == 0,
                );
            }

            c.txt(x2, rb1 + 227, sw2, "AI enhancement level (quality / speed)", 12, true, WHITE);
            let um_y = rb1 + 243;
            c.seg_track(x2, um_y, sw2, 26);
            let um_items = [
                ("auto", "Auto"),
                ("fast", "Fast ~20m"),
                ("temporal_ai", "Temporal AI ~35m"),
                ("deep_ai", "Max AI"),
            ];
            for (i, (value, label)) in um_items.iter().enumerate() {
                let sx = x2 + (i as i32 * sw2) / 4;
                let nx = x2 + ((i as i32 + 1) * sw2) / 4;
                self.seg_btn(
                    c,
                    sx,
                    um_y,
                    nx - sx,
                    26,
                    &format!("upscale_mode:{value}"),
                    label,
                    self.edit.extra.upscale_mode == *value,
                    i == 0,
                );
            }
            let um_desc = match self.edit.extra.upscale_mode.as_str() {
                "fast" => "Detail Recon + Lanczos-3 + CAS + Rec 709 (~18-25m per 90m film).",
                "temporal_ai" => "Multi-Frame Recurrent / Temporal Neural VSR (~30-45m NPU, live on NPU or GPU).",
                "deep_ai" => "Studio Max VSR: Deform+Mamba / FlashVSR 1-Step on GPU, full neural on NPU.",
                _ => "Auto: Recurrent NPU-VSR, Deform+Mamba / FlashVSR on GPU, Fast on CPU.",
            };
            c.txt(x2, rb1 + 272, sw2, um_desc, 11, false, MUTED);

            // Right Bottom Dock: Runtime Settings Summary (studio.json)
            let lc_y = top + top_rh + 10;
            let lc_h = (top + ph - lc_y).max(168);
            let lb2 = c.dock_pane(
                rx,
                lc_y,
                rw,
                lc_h,
                "SETTINGS SUMMARY · studio.json",
                if self.settings_validation.starts_with("Valid") { "VALID" } else { "CHECK" },
                if self.settings_validation.starts_with("Valid") { GREEN } else { AMBER },
            );
            let path_str = crate::engine_cli::studio_settings_path().display().to_string();
            c.txt(x2, lb2 + 4, sw2, &self.settings_validation, 12, true, CYAN);
            c.txt(x2, lb2 + 20, sw2, &format!("File: {path_str}"), 11, false, MUTED);

            // Live quick-toggle summary rows reading & editing real `studio.json` keys
            // (all existing controls preserved alongside new Disc Format & Auto-repair toggles).
            let cur_container = self.studio_settings.get_text("output.container").unwrap_or_else(|_| "mp4".into());
            let cur_timing = self.studio_settings.get_text("nle.frame_timing").unwrap_or_else(|_| "cfr".into());
            let cur_disc_fmt = self.studio_settings.get_text("disc.output_container").unwrap_or_else(|_| "auto".into());
            let cur_auto_repair = self.studio_settings.get_bool("disc.auto_damage_recovery").unwrap_or(true);
            let cur_space = self.studio_settings.get_text("video.color_space").unwrap_or_else(|_| "rec709".into());
            let cur_layout = self.studio_settings.get_text("pro.layout").unwrap_or_else(|_| "broadcast".into());
            let cur_audio_hz = self.studio_settings.get_int("audio.sample_rate_hz").unwrap_or(48000);
            let cur_tbc = self.studio_settings.get_bool("vhs.tbc_enabled").unwrap_or(false);
            let cur_intent = self
                .studio_settings
                .get_text("upscale.quality_intent")
                .unwrap_or_else(|_| "auto".into());
            let cur_live_vsr = self
                .studio_settings
                .get_bool("upscale.capture_live_vsr")
                .unwrap_or(true);
            let intent_label = match cur_intent.as_str() {
                "archival_fidelity" => "Archival",
                "cinema_generative" => "Cinema 4K",
                _ => "Auto",
            };

            let qrow_y = lb2 + 38;
            let qw3 = (sw2 - 12) / 3;
            self.btn(
                c,
                x2,
                qrow_y,
                qw3,
                25,
                "cfg:cycle:output.container",
                &format!("Cap: {}", cur_container.replace('_', " ").to_uppercase()),
                0,
            );
            self.btn(
                c,
                x2 + qw3 + 6,
                qrow_y,
                qw3,
                25,
                "cfg:cycle:nle.frame_timing",
                &format!("NLE: {}", cur_timing.to_uppercase()),
                0,
            );
            self.btn(
                c,
                x2 + (qw3 + 6) * 2,
                qrow_y,
                sw2 - (qw3 + 6) * 2,
                25,
                "cfg:cycle:disc.output_container",
                &format!("Disc: {}", cur_disc_fmt.to_uppercase()),
                if cur_disc_fmt == "mkv" { 2 } else { 0 },
            );
            self.btn(
                c,
                x2,
                qrow_y + 30,
                qw3,
                25,
                "cfg:cycle:video.color_space",
                &format!("Color: {}", cur_space.replace('_', " ").to_uppercase()),
                0,
            );
            self.btn(
                c,
                x2 + qw3 + 6,
                qrow_y + 30,
                qw3,
                25,
                "cfg:cycle:pro.layout",
                &format!("Pro: {}", cur_layout.replace('_', " ")),
                0,
            );
            self.btn(
                c,
                x2 + (qw3 + 6) * 2,
                qrow_y + 30,
                sw2 - (qw3 + 6) * 2,
                25,
                "cfg:toggle:disc.auto_damage_recovery",
                &format!("Repair: {}", if cur_auto_repair { "On" } else { "Off" }),
                if cur_auto_repair { 2 } else { 0 },
            );

            let qrow3_y = qrow_y + 60;
            self.btn(
                c,
                x2,
                qrow3_y,
                qw3,
                25,
                "cfg:cycle:upscale.quality_intent",
                &format!("VSR: {intent_label}"),
                if cur_intent == "cinema_generative" { 2 } else { 0 },
            );
            self.btn(
                c,
                x2 + qw3 + 6,
                qrow3_y,
                qw3,
                25,
                "cfg:toggle:upscale.capture_live_vsr",
                &format!("Live VSR: {}", if cur_live_vsr { "On" } else { "Off" }),
                if cur_live_vsr { 2 } else { 0 },
            );
            self.btn(
                c,
                x2 + (qw3 + 6) * 2,
                qrow3_y,
                sw2 - (qw3 + 6) * 2,
                25,
                "cfg:toggle:vhs.tbc_enabled",
                &format!("TBC: {} · {}k", if cur_tbc { "On" } else { "Off" }, cur_audio_hz / 1000),
                if cur_tbc { 2 } else { 0 },
            );

            // R16 Resource Budget segmented control (Standard | Performance | YOLO) + All Settings
            let budget_y = qrow3_y + 30;
            let cur_budget_mode = self
                .studio_settings
                .get_text("memory_budget.mode")
                .unwrap_or_else(|_| crate::memory_budget::shared_config().mode.key().to_owned());
            c.txt(x2, budget_y, sw2, "Resource budget", 12, true, WHITE);
            self.seg_row(
                c,
                x2,
                budget_y + 16,
                sw2 - 140,
                24,
                &[
                    (
                        "cfg:set:memory_budget.mode:standard",
                        "Standard",
                        cur_budget_mode == "standard",
                    ),
                    (
                        "cfg:set:memory_budget.mode:performance",
                        "Performance",
                        cur_budget_mode == "performance",
                    ),
                    (
                        "cfg:set:memory_budget.mode:yolo",
                        "YOLO",
                        cur_budget_mode == "yolo",
                    ),
                ],
            );
            self.btn(
                c,
                x2 + sw2 - 134,
                budget_y + 16,
                134,
                24,
                "cfg:tab:5",
                "All Settings",
                1,
            );
            let live_budget = crate::memory_budget::cached_shared_status();
            let rt = live_budget.runtime_limits;
            let budget_line_1 = format!(
                "Mode: {}  ·  Ceiling: {}  ·  Reserve: {}",
                live_budget.mode.label(),
                format_ceiling_human(live_budget.system_ceiling),
                format_bytes_human(live_budget.effective_reserve),
            );
            let budget_line_2 = format!(
                "Runtime: {} cores  ·  Encodes: {}  ·  Replay: {}  ·  I/O: {}",
                rt.cpu_cores,
                rt.parallel_encodes,
                format_ceiling_human(rt.replay_ring_bytes),
                format_bytes_human(rt.io_chunk_bytes as u64),
            );
            c.txt(
                x2,
                budget_y + 44,
                sw2,
                &budget_line_1,
                11,
                true,
                if live_budget.mode.is_yolo() { AMBER } else { CYAN },
            );
            c.txt(x2, budget_y + 59, sw2, &budget_line_2, 11, false, SOFT);
        } else {
            // =================================================================
            // TABS 1..5: FULL SETTINGS CATEGORY EDITOR & STUDIO JSON VIEW
            // Exposes every Broadcast/Studio, Audio/Video, NLE/Color,
            // Disc/Tape/Compute and studio.json registry key with live editing,
            // validation, origin provenance, and atomic persistence.
            // =================================================================
            self.draw_settings_registry_browser(c, left, top, full_w, ph);
        }

        // Settings Footer Row: Reset, Export, Validate Settings, Save studio.json, Apply.
        self.btn(c, left, footer_y, 88, 34, "reset", "Reset", 0);
        self.btn(c, left + 96, footer_y, 92, 34, "export", design::EXPORT, 0);
        self.btn(c, left + 196, footer_y, 136, 34, "cfg:validate", "Validate Config", 0);
        self.btn(c, left + 340, footer_y, 120, 34, "cfg:reload", "Reload JSON", 0);
        self.btn(c, left + 468, footer_y, 146, 34, "cfg:save", "Save studio.json", 2);
        self.btn(
            c,
            w - left - 152,
            footer_y,
            152,
            34,
            "apply",
            if active > 0 { "Job running" } else { design::APPLY },
            1,
        );
    }

    fn draw_settings_registry_browser(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, h: i32) {
        let is_json_tab = self.settings_tab == 5;
        let title = match self.settings_tab {
            1 => "BROADCAST · STREAMING · OUTPUT · HOTKEYS",
            2 => "AUDIO MIXER · FILTERS · VIDEO CANVAS · COLOR",
            3 => "NLE INTERCHANGE · TIMECODE · COLOR · PROXIES",
            4 => "OPTICAL DISC · MULTI-LANGUAGE · VHS/TBC · COMPUTE",
            6 => "SCENE TRANSITIONS",
            _ => "ALL SETTINGS · STUDIO.JSON",
        };
        let list_w = if is_json_tab { (w * 60) / 100 } else { w };
        let views = self.settings_category_keys(self.settings_tab);
        let body = c.dock_pane(
            x,
            y,
            list_w,
            h,
            title,
            &format!("{} KEYS", views.len()),
            CYAN,
        );
        let ix = x + 12;
        let iw = list_w - 24;

        if self.settings_tab == 6 {
            let local = self.scene_options().map(|(name, _)| name.clone());
            let label = local.as_ref().map(|s| format!("Scene · {s}")).unwrap_or_else(|| "Cued scene".into());
            let group = (iw - 300).clamp(260, 480);
            self.seg_row(c, ix, body + 6, group, 26, &[
                ("cfg:transition_global", "Global default", local.is_none()),
                ("cfg:transition_scene", &label, local.is_some()),
            ]);
            let (key, text) = if local.is_some() { ("cfg:transition_inherit", "Use global settings") }
                else { ("cfg:transition_auto", "Automatic fade") };
            self.btn(c, ix + group + 10, body + 6, 150, 26, key, text, 0);
            self.btn(c, ix + iw - 110, body + 6, 110, 26, "capture_page", "Studio", 1);
        } else {
            // Filter search input + Clear + Mode info
            let search_editing = self.settings_editing.as_ref().is_some_and(|(k, _)| k == "@search");
            let shown_search = self
                .settings_editing
                .as_ref()
                .filter(|(k, _)| k == "@search")
                .map(|(_, d)| d.clone())
                .unwrap_or_else(|| self.settings_search.clone());
            let search_w = (iw - 220).max(160);
            let search_hot = self.hit(c, ix, body + 6, search_w, 26, "cfg:search");
            c.panel(
                ix,
                body + 6,
                search_w,
                26,
                4,
                FIELD,
                if search_editing || search_hot { CYAN } else { LINE },
            );
            c.txt(
                ix + 8,
                body + 12,
                search_w - 16,
                if shown_search.is_empty() {
                    "Filter settings by key or label..."
                } else {
                    &shown_search
                },
                12,
                false,
                if shown_search.is_empty() { MUTED } else { WHITE },
            );
            if search_editing {
                self.record_text_caret(
                    c,
                    ix,
                    body + 6,
                    search_w,
                    26,
                    ix + 8,
                    body + 12,
                    (search_w - 16).max(20),
                    20,
                    &shown_search,
                    12,
                    false,
                    false,
                );
            }
            self.btn(c, ix + search_w + 8, body + 6, 74, 26, "cfg:search_clear", "Clear", 0);
            self.btn(c, ix + search_w + 88, body + 6, (iw - search_w - 88).max(110), 26, "cfg:reset_overrides", "Reset overrides", 0);
        }

        // Blu-ray AACS KEYDB.cfg & BD+ Manager strip on Tab 4 (Disc, Tape & Compute).
        let mut rows_y = body + 40;
        if self.settings_tab == 4 {
            let custom_keydb = self
                .studio_settings
                .get_text("disc.aacs_keydb_path")
                .ok()
                .filter(|s| !s.trim().is_empty());
            if self.aacs_status.is_none() {
                self.aacs_status = Some(crate::aacs::keydb_status(custom_keydb.as_deref()));
            }
            let st = self.aacs_status.as_ref().unwrap();
            let bar_y = body + 38;
            let bar_h = 46;
            c.panel(
                ix,
                bar_y,
                iw,
                bar_h,
                6,
                FIELD,
                if st.ready() { GREEN } else { AMBER },
            );
            let title_line = if st.ready() {
                format!(
                    "Blu-ray AACS Key Database · Ready ({} discs · {} unit keys · {} VUK · {} PK · {} BD+)",
                    st.total_discs,
                    st.unit_key_discs,
                    st.vuk_discs,
                    st.processing_keys,
                    st.bdplus_tables,
                )
            } else {
                "Blu-ray AACS Key Database · Not installed (import KEYDB.cfg for encrypted Blu-ray)".into()
            };
            let sub_line = match &st.primary_path {
                Some(p) => format!("Active file: {}", p.display()),
                None => format!("Install path: {}", st.default_install_path.display()),
            };
            c.txt(
                ix + 10,
                bar_y + 6,
                iw - 256,
                &title_line,
                12,
                true,
                if st.ready() { GREEN } else { AMBER },
            );
            c.txt(ix + 10, bar_y + 24, iw - 256, &sub_line, 11, false, SOFT);
            self.btn(
                c,
                ix + iw - 242,
                bar_y + 9,
                156,
                28,
                "cfg:aacs_import",
                "Import KEYDB.cfg...",
                if st.ready() { 2 } else { 1 },
            );
            self.btn(
                c,
                ix + iw - 80,
                bar_y + 9,
                72,
                28,
                "cfg:aacs_refresh",
                "Refresh",
                0,
            );
            rows_y = bar_y + bar_h + 8;
        }

        // Paged editable rows
        let foot_h = 34;
        let row_h = 36;
        let per_page = ((y + h - foot_h - rows_y) / row_h).max(1) as usize;
        let pages = views.len().div_ceil(per_page).max(1);
        self.settings_page = self.settings_page.min(pages - 1);
        let start = self.settings_page * per_page;

        for (slot, view) in views.iter().skip(start).take(per_page).enumerate() {
            let ry = rows_y + slot as i32 * row_h;
            let row_bg = if slot % 2 == 0 { FIELD } else { mix(FIELD, PANEL, 0.5) };
            c.panel(ix, ry, iw, 32, 4, row_bg, LINE);

            let origin_col = match view.origin {
                crate::settings_registry::Origin::UserOverride => CYAN,
                crate::settings_registry::Origin::CliOrServeSession => AMBER,
                crate::settings_registry::Origin::ModePreset => GREEN,
                _ => MUTED,
            };
            let label_w = (iw - 340).max(150);
            let peer_setting = view.key == "autopilot" && !is_json_tab;
            let label = if peer_setting { "Autopilot peer access" } else { view.label };
            c.txt(ix + 8, ry + 3, label_w, label, 12, true, if view.visible { WHITE } else { MUTED });
            let origin_text = if self.scene_options().is_some()
                && view.origin == crate::settings_registry::Origin::BuiltInDefault
            {
                "Global"
            } else {
                view.origin.label()
            };
            let sub_text = match view.notice {
                Some(notice) => format!("{}  ·  {}  ·  {}", view.key, origin_text, notice),
                None => format!("{}  ·  {}", view.key, origin_text),
            };
            let sub_col = if view.notice.is_some()
                && view.origin == crate::settings_registry::Origin::BuiltInDefault
            {
                AMBER
            } else {
                origin_col
            };
            c.txt(
                ix + 8,
                ry + 17,
                label_w,
                &sub_text,
                10,
                false,
                sub_col,
            );

            let ctrl_x = ix + iw - 324;
            let val_text = match &view.value {
                crate::settings_registry::SettingValue::Int(_) if view.key == "video.transition_duration_ms"
                    && self.editor_value("video.transition_kind").is_ok_and(|kind| kind.as_text() == Some("stinger"))
                    && self.scene_options().is_none_or(|(_, opts)| opts.get("duration_ms").is_none())
                    && self.studio_settings.get_with_origin(view.key).is_ok_and(|(_, origin)|
                        matches!(origin, crate::settings_registry::Origin::BuiltInDefault | crate::settings_registry::Origin::ModePreset))
                    => "Clip length".into(),
                crate::settings_registry::SettingValue::Int(-1) if view.key.starts_with("video.transition_") => "Automatic".into(),
                crate::settings_registry::SettingValue::Bool(b) => if *b { "On".into() } else { "Off".into() },
                crate::settings_registry::SettingValue::Int(n) => n.to_string(),
                crate::settings_registry::SettingValue::Float(f) => format!("{f:.2}"),
                crate::settings_registry::SettingValue::Text(s) => {
                    let display = if view.key == "library.credits.sources_json" {
                        disc_library::actor_director_search_core::sanitize_sources_json(s)
                    } else if view.key == "streaming_outputs" {
                        crate::streaming_outputs::sanitize_state_text(s)
                    } else {
                        s.clone()
                    };
                    if display.is_empty() { "(empty)".into() }
                    else if view.key.starts_with("video.transition_") && !view.key.ends_with("_path") { display.replace('_', " ") }
                    else { display.chars().take(24).collect() }
                }
            };

            if !view.visible {
                self.btn(c, ctrl_x, ry + 3, 250, 26, "capmode:professional", "Professional Mode", 0);
            } else {
                let rule = self
                    .studio_settings
                    .descriptor(view.key)
                    .map(|d| d.rule)
                    .unwrap_or(crate::settings_registry::Rule::Text);
                match rule {
                    crate::settings_registry::Rule::Text if peer_setting => {
                        let saved = view.value.as_text()
                            .and_then(|raw| crate::engine_cli::operation_defaults("autopilot", raw).ok())
                            .map(|fields| fields.get("peer_access").and_then(serde_json::Value::as_bool).unwrap_or(true));
                        self.seg_row(c, ctrl_x, ry + 3, 250, 26, &[
                            (r#"cfg:set:autopilot:{"peer_access":false}"#, "Off", saved == Some(false)),
                            (r#"cfg:set:autopilot:{"peer_access":true}"#, "On", saved == Some(true)),
                        ]);
                    }
                    crate::settings_registry::Rule::Boolean => {
                        let on = view.value.as_bool().unwrap_or(false);
                        self.btn(
                            c,
                            ctrl_x,
                            ry + 3,
                            110,
                            26,
                            &format!("cfg:toggle:{}", view.key),
                            if on { "Enabled" } else { "Disabled" },
                            if on { 2 } else { 0 },
                        );
                        if view.notice.is_some() {
                            let badge = if on { "FLV multitrack" } else { "FLV single-track" };
                            c.txt(ctrl_x + 118, ry + 9, 132, badge, 10, true, AMBER);
                        }
                    }
                    crate::settings_registry::Rule::Choice(_) if view.key == "memory_budget.mode" => {
                        let cur_mode = view.value.as_text().unwrap_or("standard");
                        self.seg_row(
                            c,
                            ctrl_x,
                            ry + 3,
                            250,
                            26,
                            &[
                                (
                                    "cfg:set:memory_budget.mode:standard",
                                    "Standard",
                                    cur_mode == "standard",
                                ),
                                (
                                    "cfg:set:memory_budget.mode:performance",
                                    "Performance",
                                    cur_mode == "performance",
                                ),
                                (
                                    "cfg:set:memory_budget.mode:yolo",
                                    "YOLO",
                                    cur_mode == "yolo",
                                ),
                            ],
                        );
                    }
                    crate::settings_registry::Rule::Choice(_) if view.key == "ui.window_backend" => {
                        let cur_backend = view.value.as_text().unwrap_or("auto");
                        self.seg_row(
                            c,
                            ctrl_x,
                            ry + 3,
                            250,
                            26,
                            &[
                                (
                                    "cfg:set:ui.window_backend:auto",
                                    "Auto",
                                    cur_backend == "auto",
                                ),
                                ("cfg:set:ui.window_backend:x11", "X11", cur_backend == "x11"),
                                (
                                    "cfg:set:ui.window_backend:wayland",
                                    "Wayland",
                                    cur_backend == "wayland",
                                ),
                            ],
                        );
                    }
                    crate::settings_registry::Rule::Choice(_)
                    | crate::settings_registry::Rule::IntChoice(_) => {
                        self.btn(
                            c,
                            ctrl_x,
                            ry + 3,
                            250,
                            26,
                            &format!("cfg:cycle:{}", view.key),
                            &format!("{val_text}  ▸"),
                            2,
                        );
                    }
                    crate::settings_registry::Rule::Positive
                    | crate::settings_registry::Rule::AtLeastOne
                    | crate::settings_registry::Rule::PositiveU32
                    | crate::settings_registry::Rule::NonNegativeU32
                    | crate::settings_registry::Rule::NonNegativeU64
                    | crate::settings_registry::Rule::Mpeg1Layer3Bitrate
                    | crate::settings_registry::Rule::NonNegative
                    | crate::settings_registry::Rule::ZeroOrAtLeast(_)
                    | crate::settings_registry::Rule::AnyInt
                    | crate::settings_registry::Rule::AnyFloat
                    | crate::settings_registry::Rule::PictureSize
                    | crate::settings_registry::Rule::PictureSizeOrKeep
                    | crate::settings_registry::Rule::Port
                    | crate::settings_registry::Rule::Fraction
                    | crate::settings_registry::Rule::PositiveFraction
                    | crate::settings_registry::Rule::Percentage
                    | crate::settings_registry::Rule::SoundLevel
                    | crate::settings_registry::Rule::SilenceThresholdDb
                    | crate::settings_registry::Rule::BoundedInt { .. }
                    | crate::settings_registry::Rule::BoundedFloat { .. }
                    | crate::settings_registry::Rule::MinInt { .. }
                    | crate::settings_registry::Rule::MonitorIndex
                    | crate::settings_registry::Rule::DisplayDpi
                    | crate::settings_registry::Rule::PixelExtent { .. }
                    | crate::settings_registry::Rule::AudioBitrate
                    | crate::settings_registry::Rule::LimiterAttackMs
                    | crate::settings_registry::Rule::LimiterReleaseMs
                    | crate::settings_registry::Rule::LimiterLookaheadMs
                    | crate::settings_registry::Rule::HoldTimeMs
                    | crate::settings_registry::Rule::GainDb
                    | crate::settings_registry::Rule::SignedUnit
                    | crate::settings_registry::Rule::TiffResolution => {
                        let editing = self.settings_editing.as_ref().is_some_and(|(k, _)| k == view.key);
                        let shown = self
                            .settings_editing
                            .as_ref()
                            .filter(|(k, _)| k == view.key)
                            .map(|(_, d)| d.clone())
                            .unwrap_or(val_text);
                        let ehot = self.hit(c, ctrl_x, ry + 3, 184, 26, &format!("cfg:edit:{}", view.key));
                        c.panel(
                            ctrl_x,
                            ry + 3,
                            184,
                            26,
                            4,
                            if editing && self.all { CYAN_DIM } else { PANEL },
                            if editing || ehot { CYAN } else { LINE_HI },
                        );
                        c.txt(ctrl_x + 8, ry + 9, 168, &shown, 12, true, WHITE);
                        if editing {
                            self.record_text_caret(
                                c,
                                ctrl_x,
                                ry + 3,
                                184,
                                26,
                                ctrl_x + 8,
                                ry + 9,
                                168,
                                20,
                                &shown,
                                12,
                                true,
                                false,
                            );
                        }
                        self.btn(c, ctrl_x + 190, ry + 3, 28, 26, &format!("cfg:dec:{}", view.key), "−", 0);
                        self.btn(c, ctrl_x + 222, ry + 3, 28, 26, &format!("cfg:inc:{}", view.key), "+", 0);
                    }
                    crate::settings_registry::Rule::Text if matches!(view.key, "video.transition_stinger_path" | "video.transition_luma_path") => {
                        let field = view.key.trim_start_matches("video.transition_");
                        let file = view.value.as_text().filter(|p| !p.is_empty())
                            .and_then(|s| std::path::Path::new(s).file_name()).and_then(|s| s.to_str())
                            .unwrap_or(if field == "luma_path" { "Gradient · Choose image…" } else { "Choose video…" });
                        self.btn(c, ctrl_x, ry + 3, 250, 26, &format!("cfg:transition_file:{field}"), file, 2);
                    }
                    crate::settings_registry::Rule::Text
                    | crate::settings_registry::Rule::OutputFolder
                    | crate::settings_registry::Rule::Accelerator
                    | crate::settings_registry::Rule::ComputeDevice
                    | crate::settings_registry::Rule::LayoutScalePreference
                    | crate::settings_registry::Rule::WhipAudioTracks
                    | crate::settings_registry::Rule::EqBandsJson
                    | crate::settings_registry::Rule::SourceFiltersJson
                    | crate::settings_registry::Rule::VoiceLoudnessChannelPositions
                    | crate::settings_registry::Rule::MetadataSourcesJson
                    | crate::settings_registry::Rule::SourceBalanceSyncJson
                    | crate::settings_registry::Rule::RenderDelaySourcesJson
                    | crate::settings_registry::Rule::ScrollSourcesJson
                    | crate::settings_registry::Rule::ScrollBoundsJson
                    | crate::settings_registry::Rule::CineonSourcesJson
                    | crate::settings_registry::Rule::SgiSourcesJson
                    | crate::settings_registry::Rule::SgiNamePattern
                    | crate::settings_registry::Rule::PlainFileName
                    | crate::settings_registry::Rule::PreviewIndexName
                    | crate::settings_registry::Rule::AudioTrackLanguages
                    | crate::settings_registry::Rule::RationalFrameRate
                    | crate::settings_registry::Rule::TiffChannelBits
                    | crate::settings_registry::Rule::TiffChannelSampleFormats
                    | crate::settings_registry::Rule::PositiveIntList => {
                        let editing = self.settings_editing.as_ref().is_some_and(|(k, _)| k == view.key);
                        let shown = self
                            .settings_editing
                            .as_ref()
                            .filter(|(k, _)| k == view.key)
                            .map(|(_, d)| d.clone())
                            .unwrap_or(val_text);
                        let has_presets = view.key == "premiere_ingest.frame_rate";
                        let box_w = if has_presets { 192 } else { 250 };
                        let ehot = self.hit(c, ctrl_x, ry + 3, box_w, 26, &format!("cfg:edit:{}", view.key));
                        c.panel(
                            ctrl_x,
                            ry + 3,
                            box_w,
                            26,
                            4,
                            if editing && self.all { CYAN_DIM } else { PANEL },
                            if editing || ehot { CYAN } else { LINE_HI },
                        );
                        c.txt(ctrl_x + 8, ry + 9, box_w - 16, &shown, 12, false, WHITE);
                        if editing {
                            self.record_text_caret(
                                c,
                                ctrl_x,
                                ry + 3,
                                box_w,
                                26,
                                ctrl_x + 8,
                                ry + 9,
                                box_w - 16,
                                20,
                                &shown,
                                12,
                                false,
                                false,
                            );
                        }
                        if has_presets {
                            self.btn(
                                c,
                                ctrl_x + box_w + 6,
                                ry + 3,
                                52,
                                26,
                                &format!("cfg:cycle:{}", view.key),
                                "Preset",
                                0,
                            );
                        }
                    }
                }
            }

            let is_override = view.origin == crate::settings_registry::Origin::UserOverride;
            let clear_key = if is_override {
                format!("cfg:clear:{}", view.key)
            } else {
                String::new()
            };
            self.btn(c, ix + iw - 66, ry + 3, 60, 26, &clear_key, "Default", 0);
        }

        // Pagination footer
        let fy = y + h - foot_h + 4;
        c.txt(
            ix,
            fy + 5,
            240,
            &format!("Page {} of {}   ·   {}", self.settings_page + 1, pages, self.settings_validation),
            11,
            false,
            SOFT,
        );
        self.btn(c, ix + iw - 120, fy, 56, 26, if self.settings_page > 0 { "cfg:prev" } else { "" }, "Prev", 0);
        self.btn(c, ix + iw - 58, fy, 58, 26, if self.settings_page + 1 < pages { "cfg:next" } else { "" }, "Next", 0);

        // Right-side formatted configuration summary pane on Tab 5 ("All Settings"):
        // human-readable labeled lines only, zero raw JSON rendered on canvas.
        if is_json_tab {
            let gap = 10;
            let jx = x + list_w + gap;
            let jw = w - list_w - gap;
            let jb = c.dock_pane(jx, y, jw, h, "CONFIGURATION SUMMARY", "VALIDATED", GREEN);
            let live_budget = crate::memory_budget::cached_shared_status();
            let rt = live_budget.runtime_limits;
            let mut summary_lines: Vec<(String, u32, bool)> = vec![
                (
                    format!("Product mode: {}", self.studio_settings.mode().label()),
                    WHITE,
                    true,
                ),
                (
                    format!(
                        "Resource budget: {}  ·  Ceiling: {}",
                        live_budget.mode.label(),
                        format_ceiling_human(live_budget.system_ceiling),
                    ),
                    if live_budget.mode.is_yolo() { AMBER } else { CYAN },
                    true,
                ),
                (
                    format!(
                        "Accelerator ceiling: {}  ·  Reserve: {}",
                        format_ceiling_human(live_budget.accelerator_ceiling),
                        format_bytes_human(live_budget.effective_reserve),
                    ),
                    SOFT,
                    false,
                ),
                (
                    format!(
                        "Runtime: {} cores  ·  Encodes: {}  ·  Replay: {}  ·  I/O: {}",
                        rt.cpu_cores,
                        rt.parallel_encodes,
                        format_ceiling_human(rt.replay_ring_bytes),
                        format_bytes_human(rt.io_chunk_bytes as u64),
                    ),
                    SOFT,
                    false,
                ),
                (format!("Status: {}", self.settings_validation), CYAN, false),
                (
                    format!(
                        "Active overrides ({}):",
                        self.studio_settings.override_count()
                    ),
                    WHITE,
                    true,
                ),
            ];
            let mut override_rows = 0usize;
            for item in self.studio_settings.describe() {
                if item.origin == crate::settings_registry::Origin::UserOverride
                    && item.key != crate::settings_registry::MODE_KEY
                {
                    let val_display = match &item.value {
                        crate::settings_registry::SettingValue::Bool(b) => {
                            if *b { "On".to_owned() } else { "Off".to_owned() }
                        }
                        crate::settings_registry::SettingValue::Int(n) => n.to_string(),
                        crate::settings_registry::SettingValue::Float(f) => format!("{f:.2}"),
                        crate::settings_registry::SettingValue::Text(s) => {
                            let display = if item.key == "library.credits.sources_json" {
                                disc_library::actor_director_search_core::sanitize_sources_json(s)
                            } else if item.key == "streaming_outputs" {
                                crate::streaming_outputs::sanitize_state_text(s)
                            } else {
                                s.clone()
                            };
                            if display.is_empty() {
                                "(empty)".to_owned()
                            } else {
                                display.chars().take(28).collect()
                            }
                        }
                    };
                    summary_lines.push((
                        format!("{} = {}", item.label, val_display),
                        SOFT,
                        false,
                    ));
                    override_rows += 1;
                }
            }
            if override_rows == 0 {
                summary_lines.push((
                    "All settings at mode presets and defaults.".to_owned(),
                    MUTED,
                    false,
                ));
            }
            let max_lines = ((y + h - jb - 16) / 18).max(4) as usize;
            for (idx, (line, color, bold)) in summary_lines.iter().take(max_lines).enumerate() {
                let clipped: String = line.chars().take(54).collect();
                c.txt(
                    jx + 10,
                    jb + 8 + idx as i32 * 18,
                    jw - 20,
                    &clipped,
                    11,
                    *bold,
                    *color,
                );
            }
        }
    }

    fn handle_settings_studio_json_action(&mut self, key: &str) -> Option<R<()>> {
        if key == "cfg:transitions" || key.starts_with("cfg:transition_") {
            return Some(self.transition_controls(key));
        }
        if let Some(tab_str) = key.strip_prefix("cfg:tab:") {
            if let Ok(tab) = tab_str.parse::<usize>() {
                let _ = self.commit_studio_json_edit();
                self.settings_tab = tab.min(5);
                self.settings_page = 0;
                return Some(Ok(()));
            }
        }
        match key {
            "cfg:open_broadcast" => {
                self.page = Page::Settings;
                self.settings_tab = 1;
                self.settings_page = 0;
                return Some(Ok(()));
            }
            "cfg:open_audio" => {
                self.page = Page::Settings;
                self.settings_tab = 2;
                self.settings_page = 0;
                return Some(Ok(()));
            }
            "cfg:open_nle" => {
                self.page = Page::Settings;
                self.settings_tab = 3;
                self.settings_page = 0;
                return Some(Ok(()));
            }
            "cfg:prev" => {
                self.settings_page = self.settings_page.saturating_sub(1);
                return Some(Ok(()));
            }
            "cfg:next" => {
                self.settings_page = self.settings_page.saturating_add(1);
                return Some(Ok(()));
            }
            "cfg:search" => {
                let _ = self.commit_studio_json_edit();
                self.settings_editing = Some(("@search".into(), self.settings_search.clone()));
                self.all = true;
                return Some(Ok(()));
            }
            "cfg:aacs_refresh" => {
                let custom = self
                    .studio_settings
                    .get_text("disc.aacs_keydb_path")
                    .ok()
                    .filter(|s| !s.trim().is_empty());
                let st = crate::aacs::keydb_status(custom.as_deref());
                let msg = if st.ready() {
                    format!(
                        "Blu-ray AACS ready: {} discs ({} unit keys, {} VUK, {} PK).",
                        st.total_discs, st.unit_key_discs, st.vuk_discs, st.processing_keys
                    )
                } else {
                    format!(
                        "No KEYDB.cfg found yet (default folder: {}).",
                        st.default_install_path.display()
                    )
                };
                self.aacs_status = Some(st);
                self.status = msg;
                return Some(Ok(()));
            }
            "cfg:aacs_import" => {
                let Some(picked) = crate::native::pick(self.win, false, "Select Blu-ray AACS KEYDB.cfg") else {
                    return Some(Ok(()));
                };
                match crate::aacs::import_keydb(&picked) {
                    Ok(st) => {
                        let installed = st.default_install_path.display().to_string();
                        let _ = self.apply_studio_json_setting("disc.aacs_keydb_path", &installed);
                        self.status = format!(
                            "Imported KEYDB.cfg ({} discs, {} processing keys) to {installed}.",
                            st.total_discs, st.processing_keys
                        );
                        self.aacs_status = Some(st);
                        return Some(Ok(()));
                    }
                    Err(e) => return Some(Err(e)),
                }
            }
            "cfg:search_clear" => {
                self.settings_search.clear();
                self.settings_editing = None;
                self.settings_page = 0;
                return Some(Ok(()));
            }
            "cfg:validate" => {
                if let Err(e) = self.commit_studio_json_edit() {
                    return Some(Err(e));
                }
                self.refresh_settings_validation();
                let findings = self.studio_settings.audit();
                if findings.is_empty() {
                    self.status = format!("Settings validated cleanly ({}).", self.settings_validation);
                    return Some(Ok(()));
                }
                return Some(Err(format!(
                    "Settings validation found {}: {}",
                    findings[0].key, findings[0].reason
                )));
            }
            "cfg:reload" => {
                self.settings_editing = None;
                return Some(self.reload_studio_settings_from_disk().map(|()| {
                    self.load_cap_selection();
                    let _ = crate::engine_cli::sync_memory_budget_settings();
                    let _ = crate::engine_cli::sync_hardware_decode_settings();
                    self.enforce_preview_cache_budget();
                    self.sync_window_scale();
                    self.refresh_settings_validation();
                    self.status = "Reloaded settings configuration from disk.".into();
                }));
            }
            "cfg:save" => {
                if let Err(e) = self.commit_studio_json_edit() {
                    return Some(Err(e));
                }
                return Some(crate::engine_cli::save_runtime_settings(&self.studio_settings).map(|()| {
                    let _ = crate::engine_cli::sync_memory_budget_settings();
                    self.sync_ab_compare_bool_defaults();
                    let _ = crate::engine_cli::sync_hardware_decode_settings();
                    self.refresh_settings_validation();
                    self.status = format!(
                        "Saved settings configuration ({}).",
                        crate::engine_cli::studio_settings_path().display()
                    );
                }));
            }
            "cfg:reset_overrides" => {
                if self.locked("apply") {
                    return Some(Err("Settings unlock when all jobs finish or stop.".into()));
                }
                self.settings_editing = None;
                self.studio_settings.reset_user_overrides();
                crate::overrides::remove_cli_override("accelerator");
                crate::overrides::remove_cli_override("memory_budget_mode");
                crate::overrides::remove_cli_override("stream_max_buffer_frames");
                crate::overrides::remove_cli_override("stream_max_fanout_frames");
                crate::overrides::remove_cli_override("hardware_decode_enabled");
                crate::overrides::remove_cli_override("hardware_decode_av1_enabled");
                crate::overrides::remove_cli_override("hardware_decode_av1_verify_window_frames");
                crate::overrides::remove_cli_override("hardware_decode_av1_verify_max_plane_mae");
                self.studio_settings.clear_layer(
                    crate::settings_registry::Origin::CliOrServeSession,
                    "accelerator",
                );
                let _ = crate::overrides::save_accelerator_options("auto", 256, 16, 16.667);
                let _ = crate::overrides::save_grain_mode("off");
                let _ = crate::overrides::save_accelerator_setting("adv.media_recovery_folders", "");
                let _ = crate::overrides::save_accelerator_setting(
                    "adv.media_recovery_search_depth",
                    &crate::moved_media::DEFAULT_SEARCH_DEPTH.to_string(),
                );
                let _ = crate::overrides::save_accelerator_setting(
                    "adv.media_recovery_verify_digest",
                    "true",
                );
                let _ = crate::overrides::save_accelerator_setting(
                    "adv.media_recovery_max_matches",
                    &crate::moved_media::DEFAULT_MAX_MATCHES.to_string(),
                );
                let _ = crate::overrides::save_accelerator_setting("adv.media_recovery_workers", "0");
                let _ = crate::accelerator::configure_from_settings("auto", 256, 16, 16.667);
                for target in [&mut self.edit.extra, &mut self.cfg.extra] {
                    target.accelerator = "auto".into();
                    target.accelerator_tile = 256;
                    target.accelerator_halo = 16;
                    target.accelerator_budget_ms = 16.667;
                    target.denoise_grain_mode = "off".into();
                    target.recovery_folders.clear();
                    target.recovery_search_depth = crate::moved_media::DEFAULT_SEARCH_DEPTH;
                    target.recovery_verify_digest = true;
                    target.recovery_max_matches = crate::moved_media::DEFAULT_MAX_MATCHES;
                    target.recovery_workers = 0;
                }
                for cap_key in [
                    crate::capture_select::SOURCE_KEY,
                    crate::capture_select::REGION_KEY,
                    crate::capture_select::REGION_MODE_KEY,
                    crate::capture_select::DPI_FRAMING_KEY,
                    crate::capture_select::WINDOW_METHOD_KEY,
                    crate::capture_select::CAPTURE_CURSOR_KEY,
                ] {
                    self.studio_settings
                        .clear_layer(crate::settings_registry::Origin::Profile, cap_key);
                    self.studio_settings
                        .clear_layer(crate::settings_registry::Origin::CliOrServeSession, cap_key);
                }
                return Some(crate::engine_cli::save_runtime_settings(&self.studio_settings).and_then(|()| {
                    let _ = crate::engine_cli::prune_metadata_credentials_for_sources_json("");
                    self.mcp.sync_remote(&self.studio_settings)?;
                    self.mcp.sync_camera()?;
                    self.load_cap_selection();
                    let _ = crate::engine_cli::sync_memory_budget_settings();
                    let _ = crate::engine_cli::sync_hardware_decode_settings();
                    self.enforce_preview_cache_budget();
                    self.sync_window_scale();
                    self.sync_ab_compare_bool_defaults();
                    self.refresh_settings_validation();
                    self.status = "Reset overrides to mode presets and defaults.".into();
                    Ok(())
                }));
            }
            _ => {}
        }
        if let Some(rest) = key.strip_prefix("cfg:set:") {
            let Some((setting_key, setting_val)) = rest.split_once(':') else {
                return Some(Err("Invalid setting assignment".into()));
            };
            return Some(self.apply_studio_json_setting(setting_key, setting_val));
        }
        if let Some(setting_key) = key.strip_prefix("cfg:toggle:") {
            let cur = self.editor_value(setting_key).ok().and_then(|v| v.as_bool()).unwrap_or(false);
            return Some(self.apply_studio_json_setting(setting_key, if cur { "false" } else { "true" }));
        }
        if let Some(setting_key) = key.strip_prefix("cfg:cycle:") {
            if let Some(crate::settings_registry::Rule::IntChoice(list)) = self
                .studio_settings
                .descriptor(setting_key)
                .map(|d| d.rule)
                .filter(|r| matches!(r, crate::settings_registry::Rule::IntChoice(l) if !l.is_empty()))
            {
                let cur = self
                    .editor_value(setting_key)
                    .ok()
                    .and_then(|v| v.as_int())
                    .unwrap_or(i128::from(list[0]));
                let next = match list.iter().position(|c| i128::from(*c) == cur) {
                    Some(pos) => list[(pos + 1) % list.len()],
                    None => list[0],
                };
                return Some(self.apply_studio_json_setting(setting_key, &next.to_string()));
            }
            let choices = if setting_key == "premiere_ingest.frame_rate" {
                crate::premiere_ingest::FRAME_RATE_CHOICES
            } else {
                match self.studio_settings.descriptor(setting_key).map(|d| d.rule) {
                    Some(crate::settings_registry::Rule::Choice(list)) if !list.is_empty() => list,
                    _ => return Some(Err(format!("Setting {setting_key} is not a choice list"))),
                }
            };
            let cur = self
                .editor_value(setting_key)
                .ok()
                .and_then(|v| v.as_text().map(str::to_owned))
                .unwrap_or_default();
            let next = match choices.iter().position(|c| *c == cur) {
                Some(pos) => choices[(pos + 1) % choices.len()],
                None => choices[0],
            };
            return Some(self.apply_studio_json_setting(setting_key, next));
        }
        if let Some(setting_key) = key.strip_prefix("cfg:inc:").or_else(|| key.strip_prefix("cfg:dec:")) {
            let inc = key.starts_with("cfg:inc:");
            let Some(desc) = self.studio_settings.descriptor(setting_key).cloned() else {
                return Some(Err(format!("Unknown setting {setting_key}")));
            };
            let val = self.editor_value(setting_key).ok()?;
            let next_str = match (desc.kind, desc.rule, val) {
                (
                    crate::settings_registry::ValueType::Int,
                    _,
                    crate::settings_registry::SettingValue::Int(n),
                ) if matches!(
                    setting_key,
                    "ad_breaks.stream_chunk_bytes" | "ad_breaks.audio_working_bytes"
                ) => {
                    let step = 65_536i128;
                    let next = if inc {
                        n.saturating_add(step)
                    } else {
                        n.saturating_sub(step).max(0)
                    };
                    next.to_string()
                }
                (
                    crate::settings_registry::ValueType::Int,
                    _,
                    crate::settings_registry::SettingValue::Int(n),
                ) if setting_key == "restore_presets.target_height" => {
                    let next = if inc {
                        if n < 16 { 16 } else { (n + 16).min(4320) }
                    } else if n <= 16 {
                        0
                    } else {
                        n - 16
                    };
                    next.to_string()
                }
                (
                    crate::settings_registry::ValueType::Int,
                    crate::settings_registry::Rule::PictureSize | crate::settings_registry::Rule::PictureSizeOrKeep,
                    crate::settings_registry::SettingValue::Int(n),
                ) => {
                    let step = 16i128;
                    let next = if inc { n.saturating_add(step) } else { (n - step).max(2) };
                    next.to_string()
                }
                (
                    crate::settings_registry::ValueType::Int,
                    crate::settings_registry::Rule::PixelExtent { min, max },
                    crate::settings_registry::SettingValue::Int(n),
                ) => {
                    let step = if max <= 512 { 4i128 } else { 40i128 };
                    let next = if inc { n.saturating_add(step) } else { n.saturating_sub(step) }
                        .clamp(i128::from(min), i128::from(max));
                    next.to_string()
                }
                (
                    crate::settings_registry::ValueType::Int,
                    crate::settings_registry::Rule::Mpeg1Layer3Bitrate,
                    crate::settings_registry::SettingValue::Int(n),
                ) => {
                    const RATES: [i128; 14] =
                        [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
                    let pos = RATES.iter().position(|&r| r >= n).unwrap_or(10);
                    let next_idx = if inc {
                        (pos + 1).min(RATES.len() - 1)
                    } else {
                        pos.saturating_sub(1)
                    };
                    RATES[next_idx].to_string()
                }
                (
                    crate::settings_registry::ValueType::Int,
                    rule,
                    crate::settings_registry::SettingValue::Int(n),
                ) => {
                    let step = if n.abs() >= 1000 { 1000 } else if n.abs() >= 100 { 10 } else { 1 };
                    let floor: i128 = match rule {
                        crate::settings_registry::Rule::Positive
                        | crate::settings_registry::Rule::AtLeastOne
                        | crate::settings_registry::Rule::PositiveU32
                        | crate::settings_registry::Rule::Port => 1,
                        crate::settings_registry::Rule::AudioBitrate => 16,
                        crate::settings_registry::Rule::NonNegative
                        | crate::settings_registry::Rule::ZeroOrAtLeast(_)
                        | crate::settings_registry::Rule::NonNegativeU32
                        | crate::settings_registry::Rule::NonNegativeU64
                        | crate::settings_registry::Rule::MonitorIndex => 0,
                        crate::settings_registry::Rule::BoundedInt { min, .. }
                        | crate::settings_registry::Rule::MinInt { min } => i128::from(min),
                        _ => i128::from(i64::MIN / 2),
                    };
                    let mut next = if inc {
                        let next = match rule {
                            crate::settings_registry::Rule::ZeroOrAtLeast(min)
                                if n < i128::from(min) =>
                            {
                                i128::from(min)
                            }
                            _ => n.saturating_add(step),
                        };
                        if matches!(
                            rule,
                            crate::settings_registry::Rule::PositiveU32
                                | crate::settings_registry::Rule::NonNegativeU32
                        ) {
                            next.min(i128::from(u32::MAX))
                        } else if rule == crate::settings_registry::Rule::NonNegativeU64 {
                            next.min(i128::from(u64::MAX))
                        } else if rule == crate::settings_registry::Rule::AudioBitrate {
                            next.min(2304)
                        } else if let crate::settings_registry::Rule::BoundedInt { max, .. } = rule
                        {
                            next.min(i128::from(max))
                        } else if rule == crate::settings_registry::Rule::MonitorIndex {
                            next.min(i128::from(
                                disc_library::projector_limits::live_display_count()
                                    .saturating_sub(1) as i64,
                            ))
                        } else {
                            next
                        }
                    } else {
                        match rule {
                            crate::settings_registry::Rule::ZeroOrAtLeast(min)
                                if n > 0 && n - step < i128::from(min) =>
                            {
                                0
                            }
                            _ => (n - step).max(floor),
                        }
                    };
                    if setting_key == "audio_track_splitter.padding_ms" {
                        next = next.clamp(0, 10_000);
                    } else if setting_key == "audials_autotag.padding_ms" {
                        next = next.clamp(0, 20_000);
                    }
                    next.to_string()
                }
                (
                    crate::settings_registry::ValueType::Float,
                    rule,
                    crate::settings_registry::SettingValue::Float(f),
                ) => {
                    let step = if matches!(
                        setting_key,
                        "audio_track_splitter.min_silence_seconds"
                            | "audials_autotag.min_silence_seconds"
                    ) {
                        if f < 2.0 { 0.1 } else { 0.5 }
                    } else if setting_key == "watch_folder_auto_convert.backoff_growth" {
                        0.25
                    } else {
                        match rule {
                            crate::settings_registry::Rule::Fraction
                            | crate::settings_registry::Rule::PositiveFraction => 0.05,
                            crate::settings_registry::Rule::SignedUnit => 0.1,
                            crate::settings_registry::Rule::DisplayDpi => 24.0,
                            _ => 1.0,
                        }
                    };
                    let mut next = if inc { f + step } else { f - step };
                    if rule == crate::settings_registry::Rule::SoundLevel {
                        next = next.clamp(-70.0, 0.0);
                    } else if rule == crate::settings_registry::Rule::SilenceThresholdDb {
                        next = next.clamp(-120.0, 0.0);
                    } else if rule == crate::settings_registry::Rule::Fraction {
                        next = next.clamp(0.0, 1.0);
                    } else if rule == crate::settings_registry::Rule::SignedUnit {
                        next = ((next * 100.0).round() / 100.0).clamp(-1.0, 1.0);
                    } else if rule == crate::settings_registry::Rule::PositiveFraction {
                        next = next.clamp(0.05, 1.0);
                    } else if rule == crate::settings_registry::Rule::Percentage {
                        next = next.clamp(0.0, 100.0);
                    } else if rule == crate::settings_registry::Rule::DisplayDpi {
                        next = next.clamp(48.0, 384.0);
                    } else if rule == crate::settings_registry::Rule::LimiterAttackMs {
                        next = next.clamp(0.5, 1000.0);
                    } else if rule == crate::settings_registry::Rule::LimiterReleaseMs {
                        next = next.clamp(0.5, 5000.0);
                    } else if rule == crate::settings_registry::Rule::LimiterLookaheadMs {
                        next = next.clamp(0.0, 250.0);
                    } else if let crate::settings_registry::Rule::BoundedFloat { min, max } = rule {
                        next = next.clamp(min, max);
                    } else if rule == crate::settings_registry::Rule::AtLeastOne && next < 1.0 {
                        next = 1.0;
                    } else if rule == crate::settings_registry::Rule::Positive && next <= 0.0 {
                        next = 0.5;
                    }
                    if matches!(
                        setting_key,
                        "audio_track_splitter.silence_threshold_db"
                            | "audials_autotag.silence_threshold_db"
                    ) {
                        next = next.clamp(-120.0, 0.0);
                    } else if matches!(
                        setting_key,
                        "audio_track_splitter.min_silence_seconds"
                            | "audials_autotag.min_silence_seconds"
                    ) {
                        next = next.clamp(0.1, 30.0);
                    } else if setting_key == "audials_autotag.min_track_seconds" {
                        next = next.clamp(0.0, 600.0);
                    }
                    format!("{next:.2}")
                }
                _ => return Some(Err(format!("Cannot step setting {setting_key}"))),
            };
            return Some(self.apply_studio_json_setting(setting_key, &next_str));
        }
        if let Some(setting_key) = key.strip_prefix("cfg:edit:") {
            if self.settings_editing.as_ref().is_some_and(|(k, _)| k == setting_key) {
                return Some(self.commit_studio_json_edit());
            }
            if let Err(e) = self.commit_studio_json_edit() {
                return Some(Err(e));
            }
            let cur = match self.editor_value(setting_key) {
                Ok(crate::settings_registry::SettingValue::Int(n)) => n.to_string(),
                Ok(crate::settings_registry::SettingValue::Float(f)) => format!("{f}"),
                Ok(crate::settings_registry::SettingValue::Text(s)) => {
                    if setting_key == "library.credits.sources_json" {
                        disc_library::actor_director_search_core::sanitize_sources_json(&s)
                    } else if setting_key == "streaming_outputs" {
                        crate::streaming_outputs::sanitize_state_text(&s)
                    } else {
                        s
                    }
                }
                Ok(crate::settings_registry::SettingValue::Bool(b)) => b.to_string(),
                Err(e) => return Some(Err(e.to_string())),
            };
            self.settings_editing = Some((setting_key.to_owned(), cur));
            self.all = true;
            self.status = format!("Editing {setting_key}. Type a value and press Enter.");
            return Some(Ok(()));
        }
        if let Some(setting_key) = key.strip_prefix("cfg:clear:") {
            if self.locked("apply") {
                return Some(Err("Settings unlock when all jobs finish or stop.".into()));
            }
            if let (Some((_, options)), Some(field)) = (self.scene_options(), setting_key.strip_prefix("video.transition_")) {
                let mut updated = options.clone();
                if let Some(obj) = updated.as_object_mut() { obj.remove(field); }
                return Some(self.save_scene_options(updated));
            }
            if setting_key.starts_with("output.virtual_camera_") || setting_key.starts_with("studio.remote_") {
                let mut candidate = self.studio_settings.clone();
                candidate.clear_user_override(setting_key);
                return Some((|| {
                    let camera = setting_key.starts_with("output.virtual_camera_");
                    if camera {
                        self.mcp.validate_camera_settings(&candidate)?;
                    }
                    crate::engine_cli::save_runtime_settings(&candidate)?;
                    self.studio_settings = candidate;
                    self.refresh_settings_validation();
                    if camera {
                        self.mcp.sync_camera()?;
                    } else {
                        self.mcp.sync_remote(&self.studio_settings)?;
                    }
                    self.status = format!("Restored {setting_key} to its default.");
                    Ok(())
                })());
            }
            self.studio_settings.clear_user_override(setting_key);
            if matches!(
                setting_key,
                "accelerator" | "accelerator_tile" | "accelerator_halo" | "accelerator_budget_ms"
            ) {
                if setting_key == "accelerator" {
                    self.studio_settings.clear_layer(
                        crate::settings_registry::Origin::CliOrServeSession,
                        "accelerator",
                    );
                }
                let default_val = match self.studio_settings.get(setting_key) {
                    Ok(crate::settings_registry::SettingValue::Text(s)) => s,
                    Ok(crate::settings_registry::SettingValue::Int(n)) => n.to_string(),
                    Ok(crate::settings_registry::SettingValue::Float(f)) => f.to_string(),
                    Ok(crate::settings_registry::SettingValue::Bool(b)) => b.to_string(),
                    Err(e) => return Some(Err(e.to_string())),
                };
                if let Err(e) =
                    self.persist_and_apply_unified_accelerator_setting(setting_key, &default_val)
                {
                    return Some(Err(e));
                }
                self.sync_unified_picture_settings();
                self.refresh_settings_validation();
                self.status = format!("Restored {setting_key} to mode preset / default.");
                return Some(Ok(()));
            }
            if setting_key == "denoise_grain.mode" {
                if let Err(e) = crate::overrides::save_grain_mode("off") {
                    return Some(Err(e));
                }
                for target in [&mut self.edit.extra, &mut self.cfg.extra] {
                    target.denoise_grain_mode = "off".into();
                    target.clear_invalid_policy_row("adv.denoise_grain_mode");
                }
                self.sync_unified_picture_settings();
                self.refresh_settings_validation();
                self.status = format!("Restored {setting_key} to mode preset / default.");
                return Some(Ok(()));
            }
            if matches!(
                setting_key,
                "media_recovery.folders"
                    | "media_recovery.search_depth"
                    | "media_recovery.verify_digest"
                    | "media_recovery.max_matches"
                    | "media_recovery.workers"
            ) {
                let default_val = match self.studio_settings.get(setting_key) {
                    Ok(crate::settings_registry::SettingValue::Text(s)) => s,
                    Ok(crate::settings_registry::SettingValue::Int(n)) => n.to_string(),
                    Ok(crate::settings_registry::SettingValue::Float(f)) => f.to_string(),
                    Ok(crate::settings_registry::SettingValue::Bool(b)) => b.to_string(),
                    Err(e) => return Some(Err(e.to_string())),
                };
                if let Err(e) =
                    self.persist_and_apply_unified_recovery_setting(setting_key, &default_val)
                {
                    return Some(Err(e));
                }
                self.sync_unified_picture_settings();
                self.refresh_settings_validation();
                self.status = format!("Restored {setting_key} to mode preset / default.");
                return Some(Ok(()));
            }
            if setting_key == "video.transition_kind" { self.sync_transition_selection(); }
            if crate::capture_select::is_capture_setting_key(setting_key) {
                self.studio_settings
                    .clear_layer(crate::settings_registry::Origin::Profile, setting_key);
                self.studio_settings
                    .clear_layer(crate::settings_registry::Origin::CliOrServeSession, setting_key);
            }
            if setting_key == "memory_budget.mode" {
                crate::overrides::remove_cli_override("memory_budget_mode");
            }
            if setting_key == "compute.parallel_encodes" {
                crate::overrides::remove_cli_override("parallel_encodes");
            }
            if setting_key == "compute.io_chunk_bytes" {
                crate::overrides::remove_cli_override("io_chunk_bytes");
            }
            match setting_key {
                "stream.max_buffer_frames" => {
                    crate::overrides::remove_cli_override("stream_max_buffer_frames");
                }
                "stream.max_fanout_frames" => {
                    crate::overrides::remove_cli_override("stream_max_fanout_frames");
                }
                "hardware_decode.enabled" => {
                    crate::overrides::remove_cli_override("hardware_decode_enabled");
                }
                "hardware_decode.av1_enabled" => {
                    crate::overrides::remove_cli_override("hardware_decode_av1_enabled");
                }
                "hardware_decode.av1_verify_window_frames" => {
                    crate::overrides::remove_cli_override("hardware_decode_av1_verify_window_frames");
                }
                "hardware_decode.av1_verify_max_plane_mae" => {
                    crate::overrides::remove_cli_override("hardware_decode_av1_verify_max_plane_mae");
                }
                _ => {}
            }
            return Some(crate::engine_cli::save_runtime_settings(&self.studio_settings).map(|()| {
                if setting_key == "library.credits.sources_json" {
                    let _ = crate::engine_cli::prune_metadata_credentials_for_sources_json("");
                }
                if crate::capture_select::is_capture_setting_key(setting_key) {
                    self.load_cap_selection();
                }
                if setting_key.starts_with("memory_budget.")
                    || matches!(
                        setting_key,
                        "compute.parallel_encodes" | "compute.io_chunk_bytes"
                    )
                {
                    let _ = crate::engine_cli::sync_memory_budget_settings();
                    self.enforce_preview_cache_budget();
                }
                if setting_key.starts_with("preview_viewport.cache_") {
                    self.enforce_preview_cache_budget();
                }
                if setting_key.starts_with("hardware_decode.") {
                    let _ = crate::engine_cli::sync_hardware_decode_settings();
                }
                if setting_key.starts_with("layout.") || setting_key == "layout_scaling" {
                    self.sync_window_scale();
                }
                if setting_key.starts_with("capture.ad_skip_") || setting_key.starts_with("ad_breaks.") {
                    self.mcp.studio_update_ad_skip_debounce(&self.studio_settings);
                }
                if setting_key == "ab_compare" || setting_key.starts_with("ab_compare.") {
                    self.sync_ab_compare_bool_defaults();
                }
                self.refresh_settings_validation();
                self.status = format!("Restored {setting_key} to mode preset / default.");
            }));
        }
        None
    }
}
