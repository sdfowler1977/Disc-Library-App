// These controls edit at the end of the value. Keep byte offsets local so
// credentials and paths are never published as surrounding text.
#[cfg(target_os = "linux")]
impl App {
    fn cursor_value(&self) -> &str {
        if self.pb_open {
            return match self.pb_editing.as_str() {
                "name" => &self.pb_name,
                "title" => &self.pb_title,
                "base_actions" => &self.pb_base_actions_buf,
                "trig_name" => &self.pb_trig_name,
                "when" => &self.pb_when,
                "action" => &self.pb_action,

                _ => "",
            };
        }
        if self.hk_open {
            return match self.hk_editing.as_str() {
                "stroke" => &self.hk_stroke,
                "target" => &self.hk_target,
                "macro_name" => &self.hk_macro_name,
                "delay" => &self.hk_macro_delay,
                "rule_id" => &self.hk_rule_id,
                "rule_scene" => &self.hk_rule_scene,
                "rule_param" => &self.hk_rule_param,
                "rule_priority" => &self.hk_rule_priority,
                "rule_hold" => &self.hk_rule_hold,
                "rule_release" => &self.hk_rule_release,

                _ => "",
            };
        }
        match self.page {
            Page::Settings => self
                .settings_editing
                .as_ref()
                .map(|v| v.1.as_str())
                .or_else(|| self.accelerator_editing.as_ref().map(|v| v.1.as_str()))
                .unwrap_or(""),
            Page::Operations => {
                self.operation
                    .field(if self.operation.dynamic_editing.is_empty() {
                        self.operation.editing
                    } else {
                        &self.operation.dynamic_editing
                    })
            }
            Page::Restore => match self.restore.editing.as_str() {
                "intake_source" => &self.restore.intake_source,
                "width" => &self.restore.width,
                "height" => &self.restore.height,
                "target" => &self.restore.target,
                "cal_source" => &self.restore.cal_source,
                "cal_output" => &self.restore.cal_output,
                "cal_size" => &self.restore.cal_size,
                "cal_setup" => &self.restore.cal_setup,
                "cal_delay_limit" => &self.restore.cal_delay_limit,
                "cal_reference" => &self.restore.cal_reference,
                "capture_source" => &self.restore.capture_source,
                "capture_output" => &self.restore.capture_output,
                "capture_size" => &self.restore.capture_size,
                "vhs_head_switch" => &self.restore.vhs_head_switch_text,
                "vhs_motion" => &self.restore.vhs_motion_text,
                "vhs_luma" => &self.restore.vhs_luma_text,
                "vhs_chroma" => &self.restore.vhs_chroma_text,
                "vhs_temporal" => &self.restore.vhs_temporal_text,
                "vhs_tracking" => &self.restore.vhs_tracking_text,
                "vhs_jitter_limit" => &self.restore.vhs_jitter_limit_text,
                "vhs_workers" => &self.restore.vhs_workers_text,
                "vhs_tune" => &self.restore.vhs_tune,
                "vhs_hum" => &self.restore.vhs_hum_text,
                "vhs_hiss" => &self.restore.vhs_hiss_text,
                "vhs_click_threshold" => &self.restore.vhs_click_threshold_text,

                _ => "",
            },
            Page::Capture => match self.cap_editing.as_str() {
                "region" => &self.cap_region_text,
                "am_source" => &self.am_source_buf,
                "am_target" => &self.am_target_buf,
                "cs_frame_rate" => &self.cs_frame_rate_buf,
                "cs_bitrate" => &self.cs_bitrate_buf,
                "pad_clip_window" => &self.pad_clip_window_buf,
                "scene" => &self.edit.extra.capture_scene,
                "layers" => &self.edit.extra.capture_layers,
                "stream" => &self.edit.extra.capture_stream,
                "card" => &self.edit.extra.capture_card,
                "bitrate" => &self.edit.extra.capture_video_bitrate_kbps,
                "fps" => &self.edit.extra.capture_fps,
                "audio_tracks" => &self.edit.extra.capture_audio_tracks,
                _ => &self.cap_title,
            },
            Page::Details => &self.title,
            Page::Batch | Page::Library => match self.lib.field.as_str() {
                "extensions" => &self.lib.extensions_draft,
                "convert-src" => &self.lib.convert_src,
                "convert-out" => &self.lib.convert_out,
                "stream-url" => &self.lib.stream_url,
                "stream-title" => &self.lib.stream_title,
                "stream-out" => &self.lib.stream_out,
                "resync-src" => &self.lib.resync_src,
                "resync-ref" => &self.lib.resync_ref,

                key => {
                    if let Some((field, index)) = key.split_once(':') {
                        index
                            .parse::<usize>()
                            .ok()
                            .and_then(|i| self.lib.disc["items"][i][field].as_str())
                            .unwrap_or("")
                    } else {
                        self.lib.disc[key].as_str().unwrap_or("")
                    }
                }
            },
            _ => "",
        }
    }
    fn delete_before_cursor(&mut self, bytes: usize) {
        if bytes == 0 || self.all {
            return;
        }
        let text = self.cursor_value();
        if let Some(suffix) = text.len().checked_sub(bytes).and_then(|i| text.get(i..)) {
            for _ in 0..suffix.chars().count() {
                self.input("\x08")
            }
        }
    }
}
