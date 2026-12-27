// These controls edit at the end of the value. Keep byte offsets local so
// credentials and paths are never published as surrounding text.

/// Geometry of the currently active text caret, recorded during [`App::draw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TextCaret {
    /// Caret position and size in logical UI coordinates.
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    /// Enclosing text field bounds in logical UI coordinates.
    field_x: i32,
    field_y: i32,
    field_w: i32,
    field_h: i32,
    /// Typography of the active field so preedit matches its font scale.
    font_size: i32,
    bold: bool,
    /// Caret rectangle in canvas buffer pixels (`[x, y, width, height]`) for
    /// compositor `zwp_text_input_v3.set_cursor_rectangle`.
    px_x: i32,
    px_y: i32,
    px_w: i32,
    px_h: i32,
}

impl App {
    /// Stable identifier for the currently focused text input field, if any.
    ///
    /// Moving focus between two fields in the same window yields a distinct
    /// identifier so the platform text-input backend can clear stale preedit
    /// and reset/re-enable the input method session.
    fn focused_text_field(&self) -> Option<String> {
        if self.pb_open {
            return (!self.pb_editing.is_empty()).then(|| format!("pb:{}", self.pb_editing));
        }
        if self.hk_open {
            return (!self.hk_editing.is_empty()).then(|| format!("hk:{}", self.hk_editing));
        }
        match self.page {
            Page::Operations => {
                if !self.operation.dynamic_editing.is_empty() {
                    Some(format!(
                        "op:{}:{}:{}",
                        self.operation.kind,
                        self.operation.list.as_deref().unwrap_or(""),
                        self.operation.dynamic_editing
                    ))
                } else if !self.operation.editing.is_empty() {
                    Some(format!(
                        "op:{}:{}",
                        self.operation.kind, self.operation.editing
                    ))
                } else {
                    None
                }
            }
            Page::Batch => (!self.lib.field.is_empty() && self.lib.queen.is_none())
                .then(|| format!("batch:{}", self.lib.field)),
            Page::Library => {
                if self.lib.field.is_empty() {
                    None
                } else if self.lib.formats_view && self.lib.field == "extensions" {
                    Some("lib:formats:extensions".into())
                } else if self.lib.convert_view {
                    Some(format!("lib:convert:{}", self.lib.field))
                } else if self.lib.stream_view {
                    Some(format!("lib:stream:{}", self.lib.field))
                } else if self.lib.resync_view && self.lib.queen.is_none() {
                    Some(format!("lib:resync:{}", self.lib.field))
                } else if self.lib.library_view && self.lib.queen.is_none() {
                    Some(format!("lib:library:{}", self.lib.field))
                } else {
                    None
                }
            }
            Page::Settings => {
                if let Some((key, _)) = &self.settings_editing {
                    Some(format!("settings:json:{key}"))
                } else if let Some((key, _)) = &self.accelerator_editing {
                    Some(format!("settings:accel:{key}"))
                } else {
                    None
                }
            }
            Page::Capture => {
                if !self.cap_editing.is_empty() {
                    Some(format!("capture:{}", self.cap_editing))
                } else if !self.is_professional() && self.capture.is_none() {
                    Some("capture:title".into())
                } else {
                    None
                }
            }
            Page::Restore => (!self.restore.editing.is_empty())
                .then(|| format!("restore:{:?}:{}", self.restore.mode, self.restore.editing)),
            Page::Details => self
                .index()
                .filter(|&i| {
                    !self.jobs[i].active()
                        && self.jobs[i].phase != "Saved"
                        && self.jobs[i].phase != "Archived"
                })
                .map(|_| format!("details:title:{}", self.selected)),
            _ => None,
        }
    }

    /// Record the active text field's caret rectangle in logical and buffer-pixel
    /// coordinates while drawing that field.
    #[allow(clippy::too_many_arguments)]
    fn record_text_caret(
        &mut self,
        c: &mut Canvas,
        field_x: i32,
        field_y: i32,
        field_w: i32,
        field_h: i32,
        text_x: i32,
        text_y: i32,
        text_w: i32,
        text_h: i32,
        shown_text: &str,
        font_size: i32,
        bold: bool,
        centered: bool,
    ) {
        let (px_tw, px_th) = c.text_size(shown_text, text_w.max(1), font_size, bold);
        let tx0 = c.px(text_x);
        let tw_max = c.px(text_w).max(1);
        let ty0 = c.px(text_y);
        let th_box = c.px(text_h).max(1);
        let clamped_tw = px_tw.min(tw_max);
        let caret_px_x = if centered {
            tx0 + (tw_max + clamped_tw) / 2
        } else {
            tx0 + clamped_tw
        }
        .clamp(tx0, tx0 + tw_max);
        let caret_px_w = c.px(2).max(1);
        let field_px_y = c.px(field_y);
        let field_px_h = c.px(field_h).max(px_th).max(1);
        let text_px_h = px_th.max(1).min(th_box);
        let text_px_y = ty0 + (th_box - text_px_h) / 2;
        let inv = if c.scale > 0.0 { 1.0 / c.scale } else { 1.0 };
        self.text_caret = Some(TextCaret {
            x: (caret_px_x as f32 * inv).round() as i32,
            y: (text_px_y as f32 * inv).round() as i32,
            w: 2,
            h: (text_px_h as f32 * inv).round().max(font_size as f32) as i32,
            field_x,
            field_y,
            field_w,
            field_h,
            font_size,
            bold,
            px_x: caret_px_x,
            px_y: field_px_y,
            px_w: caret_px_w,
            px_h: field_px_h,
        });
    }

    #[allow(dead_code)]
    fn text_caret_px(&self) -> Option<[i32; 4]> {
        self.text_caret
            .map(|caret| [caret.px_x, caret.px_y, caret.px_w, caret.px_h])
    }

    /// Draw active input-method preedit text anchored at the focused field's
    /// caret and return its buffer-pixel rectangle so the compositor candidate
    /// popup appears beside the edited text without obscuring it.
    #[allow(dead_code)]
    fn draw_preedit(&self, c: &mut Canvas, preview: &str) -> Option<[i32; 4]> {
        if preview.is_empty() || self.focused_text_field().is_none() {
            return None;
        }
        let canvas_w = ((c.w as f32) / c.scale).floor() as i32;
        let canvas_h = ((c.h as f32) / c.scale).floor() as i32;
        let caret = self.text_caret?;
        let font_size = caret.font_size.clamp(11, 16);
        let pad_x = 6;
        let max_text_w = (canvas_w - 24).max(40);
        let (pw_px, _) = c.text_size(preview, max_text_w, font_size, false);
        let text_w = (((pw_px as f32) / c.scale).ceil() as i32).clamp(16, max_text_w);
        let box_w = (text_w + pad_x * 2).min((canvas_w - 8).max(24));
        let box_h = caret.field_h.max(font_size + 8).min(canvas_h.max(1));
        let box_x = caret.x.clamp(4, (canvas_w - box_w - 4).max(4));
        let box_y = caret.field_y.clamp(2, (canvas_h - box_h - 2).max(2));
        c.panel(box_x, box_y, box_w, box_h, 4, CYAN_DIM, CYAN);
        c.fill_rect(
            box_x + pad_x,
            box_y + box_h - 3,
            (box_w - pad_x * 2).max(4),
            2,
            CYAN,
        );
        c.text(
            box_x + pad_x,
            box_y,
            (box_w - pad_x * 2).max(8),
            box_h,
            preview,
            font_size,
            false,
            WHITE,
            0,
        );
        Some([
            c.px(box_x),
            c.px(box_y),
            c.px(box_w).max(1),
            c.px(box_h).max(1),
        ])
    }

    #[allow(dead_code)]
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
                let key = if self.operation.dynamic_editing.is_empty() {
                    self.operation.editing
                } else {
                    &self.operation.dynamic_editing
                };
                if key.is_empty() {
                    ""
                } else {
                    self.operation.field(key)
                }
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

    #[allow(dead_code)]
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
