// Track per-field cursor byte offsets, selection anchors, and surrounding text
// for `zwp_text_input_v3` while supporting backward and forward
// surrounding-text deletion on valid UTF-8 boundaries.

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
        if self.midi_open {
            return (!self.midi_editing.is_empty()).then(|| format!("midi:{}", self.midi_editing));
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
                } else if !self.is_professional() && !self.has_active_capture() {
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
        let full_value = self.cursor_value();
        let cursor_prefix = if shown_text == full_value {
            let pos = self.text_cursor_byte().min(shown_text.len());
            if shown_text.is_char_boundary(pos) {
                &shown_text[..pos]
            } else {
                shown_text
            }
        } else {
            shown_text
        };
        let px_prefix_w = if cursor_prefix.len() == shown_text.len() {
            px_tw
        } else {
            c.text_size(cursor_prefix, text_w.max(1), font_size, bold).0
        };
        let tx0 = c.px(text_x);
        let tw_max = c.px(text_w).max(1);
        let ty0 = c.px(text_y);
        let th_box = c.px(text_h).max(1);
        let clamped_tw = px_tw.min(tw_max);
        let clamped_prefix = px_prefix_w.min(tw_max);
        let caret_px_x = if centered {
            if cursor_prefix.len() == shown_text.len() {
                tx0 + (tw_max + clamped_tw) / 2
            } else {
                tx0 + (tw_max - clamped_tw) / 2 + clamped_prefix
            }
        } else {
            tx0 + clamped_prefix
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
        if self.midi_open {
            return match self.midi_editing.as_str() {
                "trigger" => &self.midi_trigger_buf,
                "target" => &self.midi_target_buf,
                "profile" => &self.midi_profile_buf,
                "learn_timeout" => &self.midi_learn_timeout_buf,
                "note_hold" => &self.midi_note_hold_buf,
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
                "vhs_wow_flutter" => &self.restore.vhs_wow_flutter_text,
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

    /// Whether the currently focused field holds a masked secret (`:secret`
    /// widget field such as `passphrase`, `stream_key`, `backup_stream_key`,
    /// or `source_auth_token`) whose contents must not be published to
    /// external IMEs.
    #[allow(dead_code)]
    fn is_sensitive_text_field(&self) -> bool {
        if self.pb_open || self.hk_open || self.midi_open {
            return false;
        }
        if self.page == Page::Operations {
            let key = if self.operation.dynamic_editing.is_empty() {
                self.operation.editing
            } else {
                self.operation.dynamic_editing.as_str()
            };
            return crate::ui::is_secret_operation_field(self.operation.kind, key);
        }
        false
    }

    /// Current focused field text and UTF-8 byte `(cursor, anchor)` offsets
    /// formatted for `zwp_text_input_v3.set_surrounding_text`.
    ///
    /// Masked secret fields (`passphrase`, `stream_key`) publish empty
    /// surrounding text so secrets are never shared with external input
    /// methods.
    #[allow(dead_code)]
    fn focused_surrounding_text(&self) -> Option<disc_library::text_input::SurroundingText> {
        self.focused_text_field()?;
        if self.is_sensitive_text_field() {
            return Some(disc_library::text_input::SurroundingText::empty());
        }
        let text = self.cursor_value();
        let (cursor, anchor) = if self.all {
            (text.len(), 0)
        } else {
            let cur = self.text_cursor_byte();
            (cur, cur)
        };
        Some(disc_library::text_input::SurroundingText::from_utf8(
            text, cursor, anchor,
        ))
    }

    /// Current cursor byte offset within the active focused text field.
    /// Defaults to the end of the field when no mid-string cursor is active.
    fn text_cursor_byte(&self) -> usize {
        let text = self.cursor_value();
        let Some(field_id) = self.focused_text_field() else {
            return text.len();
        };
        match &self.text_cursor {
            Some((id, pos))
                if *id == field_id && *pos <= text.len() && text.is_char_boundary(*pos) =>
            {
                *pos
            }
            _ => text.len(),
        }
    }

    /// Position the cursor at `byte_pos` (clamped onto a valid UTF-8 boundary)
    /// inside the currently focused text field.
    #[allow(dead_code)]
    fn set_text_cursor(&mut self, byte_pos: usize) {
        let Some(field_id) = self.focused_text_field() else {
            self.text_cursor = None;
            return;
        };
        let text = self.cursor_value();
        let pos = disc_library::text_input::clamp_cursor_to_char_boundary(text, byte_pos);
        if pos < text.len() {
            self.text_cursor = Some((field_id, pos));
        } else {
            self.text_cursor = None;
        }
    }

    fn is_cursor_mid_string(&self) -> bool {
        let Some(field_id) = self.focused_text_field() else {
            return false;
        };
        let text = self.cursor_value();
        matches!(
            &self.text_cursor,
            Some((id, pos)) if *id == field_id && *pos < text.len() && text.is_char_boundary(*pos)
        )
    }

    /// Handle Left/Right/Home/End/Delete keys when a text field is focused.
    fn handle_text_cursor_key(&mut self, wp: usize) -> bool {
        if !self.is_text_input_focused() {
            return false;
        }
        match wp {
            37 => {
                // Left arrow
                let text = self.cursor_value();
                if self.all {
                    self.all = false;
                    self.set_text_cursor(0);
                } else {
                    let cur = self.text_cursor_byte();
                    let prev = text[..cur]
                        .char_indices()
                        .next_back()
                        .map_or(0, |(idx, _)| idx);
                    self.set_text_cursor(prev);
                }
                true
            }
            39 => {
                // Right arrow
                let text = self.cursor_value();
                let len = text.len();
                if self.all {
                    self.all = false;
                    self.set_text_cursor(len);
                } else {
                    let cur = self.text_cursor_byte();
                    let next = text[cur..]
                        .chars()
                        .next()
                        .map_or(len, |ch| cur + ch.len_utf8());
                    self.set_text_cursor(next);
                }
                true
            }
            36 => {
                // Home
                self.all = false;
                self.set_text_cursor(0);
                true
            }
            35 => {
                // End
                let len = self.cursor_value().len();
                self.all = false;
                self.set_text_cursor(len);
                true
            }
            46 => {
                // Forward Delete key
                let text = self.cursor_value();
                if self.all {
                    self.apply_wayland_text_commit(0, text.len(), "");
                } else {
                    let cur = self.text_cursor_byte();
                    if let Some(ch) = text[cur..].chars().next() {
                        self.apply_wayland_text_commit(0, ch.len_utf8(), "");
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn write_focused_text(&mut self, value: String) -> bool {
        if self.pb_open {
            let target = match self.pb_editing.as_str() {
                "name" => Some(&mut self.pb_name),
                "title" => Some(&mut self.pb_title),
                "base_actions" => Some(&mut self.pb_base_actions_buf),
                "trig_name" => Some(&mut self.pb_trig_name),
                "when" => Some(&mut self.pb_when),
                "action" => Some(&mut self.pb_action),
                _ => None,
            };
            if let Some(field) = target {
                *field = value;
                return true;
            }
            return false;
        }
        if self.hk_open {
            let target = match self.hk_editing.as_str() {
                "stroke" => Some(&mut self.hk_stroke),
                "target" => Some(&mut self.hk_target),
                "macro_name" => Some(&mut self.hk_macro_name),
                "delay" => Some(&mut self.hk_macro_delay),
                "rule_id" => Some(&mut self.hk_rule_id),
                "rule_scene" => Some(&mut self.hk_rule_scene),
                "rule_param" => Some(&mut self.hk_rule_param),
                "rule_priority" => Some(&mut self.hk_rule_priority),
                "rule_hold" => Some(&mut self.hk_rule_hold),
                "rule_release" => Some(&mut self.hk_rule_release),
                _ => None,
            };
            if let Some(field) = target {
                *field = value;
                return true;
            }
            return false;
        }
        if self.midi_open {
            let target = match self.midi_editing.as_str() {
                "trigger" => Some(&mut self.midi_trigger_buf),
                "target" => Some(&mut self.midi_target_buf),
                "profile" => Some(&mut self.midi_profile_buf),
                "learn_timeout" => Some(&mut self.midi_learn_timeout_buf),
                "note_hold" => Some(&mut self.midi_note_hold_buf),
                _ => None,
            };
            if let Some(field) = target {
                *field = value;
                return true;
            }
            return false;
        }
        match self.page {
            Page::Settings => {
                if let Some((active_key, draft)) = self.settings_editing.as_mut() {
                    let is_search = active_key == "@search";
                    *draft = value;
                    if is_search {
                        self.settings_search = draft.clone();
                        self.settings_page = 0;
                    }
                    return true;
                }
                if let Some((_, draft)) = self.accelerator_editing.as_mut() {
                    *draft = value;
                    return true;
                }
                false
            }
            Page::Operations => {
                let key = if self.operation.dynamic_editing.is_empty() {
                    self.operation.editing.to_owned()
                } else {
                    self.operation.dynamic_editing.clone()
                };
                if key.is_empty() {
                    return false;
                }
                if let Some(field) = self.operation.field_mut(&key) {
                    *field = value;
                    return true;
                }
                false
            }
            Page::Restore => {
                let field = match self.restore.editing.as_str() {
                    "intake_source" => &mut self.restore.intake_source,
                    "width" => &mut self.restore.width,
                    "height" => &mut self.restore.height,
                    "target" => &mut self.restore.target,
                    "cal_source" => &mut self.restore.cal_source,
                    "cal_output" => &mut self.restore.cal_output,
                    "cal_size" => &mut self.restore.cal_size,
                    "cal_setup" => &mut self.restore.cal_setup,
                    "cal_delay_limit" => &mut self.restore.cal_delay_limit,
                    "cal_reference" => &mut self.restore.cal_reference,
                    "capture_source" => &mut self.restore.capture_source,
                    "capture_output" => &mut self.restore.capture_output,
                    "capture_size" => &mut self.restore.capture_size,
                    "vhs_head_switch" => &mut self.restore.vhs_head_switch_text,
                    "vhs_motion" => &mut self.restore.vhs_motion_text,
                    "vhs_luma" => &mut self.restore.vhs_luma_text,
                    "vhs_chroma" => &mut self.restore.vhs_chroma_text,
                    "vhs_temporal" => &mut self.restore.vhs_temporal_text,
                    "vhs_tracking" => &mut self.restore.vhs_tracking_text,
                    "vhs_jitter_limit" => &mut self.restore.vhs_jitter_limit_text,
                    "vhs_workers" => &mut self.restore.vhs_workers_text,
                    "vhs_tune" => &mut self.restore.vhs_tune,
                    "vhs_hum" => &mut self.restore.vhs_hum_text,
                    "vhs_hiss" => &mut self.restore.vhs_hiss_text,
                    "vhs_wow_flutter" => &mut self.restore.vhs_wow_flutter_text,
                    "vhs_click_threshold" => &mut self.restore.vhs_click_threshold_text,
                    _ => return false,
                };
                *field = value;
                true
            }
            Page::Capture => match self.cap_editing.as_str() {
                "pad_clip_window" => {
                    self.pad_clip_window_buf = value;
                    if let Some(secs) = self
                        .pad_clip_window_buf
                        .parse::<u32>()
                        .ok()
                        .filter(|&v| v > 0)
                    {
                        match self.stream_deck.set_clip_window(secs) {
                            Ok(()) => self.persist_capture_studio_widgets(),
                            Err(e) => self.status = format!("Macro pad error: {e}"),
                        }
                    }
                    true
                }
                "am_source" => {
                    self.am_source_buf = value;
                    true
                }
                "am_target" => {
                    self.am_target_buf = value;
                    true
                }
                "cs_frame_rate" if !self.has_active_capture() => {
                    self.cs_frame_rate_buf = value;
                    if let Some(rate) = self
                        .cs_frame_rate_buf
                        .parse::<u32>()
                        .ok()
                        .filter(|&r| r > 0)
                    {
                        match self.capture_studio.set_frame_rate(rate) {
                            Ok(()) => {
                                self.edit.extra.capture_fps = rate.to_string();
                                let _ = self
                                    .mcp
                                    .studio_apply_widget_settings(&self.capture_studio);
                                self.persist_capture_studio_widgets();
                            }
                            Err(e) => self.status = format!("Capture error: {e}"),
                        }
                    }
                    true
                }
                "cs_bitrate" if !self.has_active_capture() => {
                    self.cs_bitrate_buf = value;
                    if let Some(kbps) = self
                        .cs_bitrate_buf
                        .parse::<u64>()
                        .ok()
                        .filter(|&k| k > 0)
                    {
                        match self.capture_studio.set_bitrate_kbps(kbps) {
                            Ok(()) => {
                                self.edit.extra.capture_video_bitrate_kbps = kbps.to_string();
                                let _ = self
                                    .mcp
                                    .studio_apply_widget_settings(&self.capture_studio);
                                self.persist_capture_studio_widgets();
                            }
                            Err(e) => self.status = format!("Capture error: {e}"),
                        }
                    }
                    true
                }
                "region" if !self.has_active_capture() => {
                    self.cap_region_text = value;
                    true
                }
                "scene" if !self.has_active_capture() => {
                    self.edit.extra.capture_scene = value;
                    true
                }
                "layers" if !self.has_active_capture() => {
                    self.edit.extra.capture_layers = value;
                    true
                }
                "stream" if !self.has_active_capture() => {
                    self.edit.extra.capture_stream = value;
                    true
                }
                "card" if !self.has_active_capture() => {
                    self.edit.extra.capture_card = value;
                    true
                }
                "bitrate" if !self.has_active_capture() => {
                    self.edit.extra.capture_video_bitrate_kbps = value;
                    true
                }
                "fps" if !self.has_active_capture() => {
                    self.edit.extra.capture_fps = value;
                    true
                }
                "audio_tracks" if !self.has_active_capture() => {
                    self.edit.extra.capture_audio_tracks = value;
                    true
                }
                "" if !self.is_professional() && !self.has_active_capture() => {
                    self.cap_title = value;
                    true
                }
                _ => false,
            },
            Page::Details => {
                if self.index().is_some_and(|i| {
                    !self.jobs[i].active()
                        && self.jobs[i].phase != "Saved"
                        && self.jobs[i].phase != "Archived"
                }) {
                    self.title = value;
                    true
                } else {
                    false
                }
            }
            Page::Batch | Page::Library => {
                if self.page == Page::Library
                    && self.lib.formats_view
                    && self.lib.field == "extensions"
                {
                    self.lib.extensions_draft = value;
                    return true;
                }
                if self.page == Page::Library && self.lib.convert_view {
                    match self.lib.field.as_str() {
                        "convert-src" => {
                            self.lib.convert_src = value;
                            self.sync_convert_output();
                            return true;
                        }
                        "convert-out" => {
                            self.lib.convert_out = value;
                            return true;
                        }
                        _ => return false,
                    }
                }
                if self.page == Page::Library && self.lib.stream_view {
                    match self.lib.field.as_str() {
                        "stream-url" => {
                            self.lib.stream_url = value;
                            return true;
                        }
                        "stream-title" => {
                            self.lib.stream_title = value;
                            return true;
                        }
                        "stream-out" => {
                            self.lib.stream_out = value;
                            return true;
                        }
                        _ => return false,
                    }
                }
                if self.lib.queen.is_some() || self.lib.field.is_empty() {
                    return false;
                }
                if self.page == Page::Library && self.lib.resync_view {
                    match self.lib.field.as_str() {
                        "resync-src" => {
                            self.lib.resync_src = value;
                            return true;
                        }
                        "resync-ref" => {
                            self.lib.resync_ref = value;
                            return true;
                        }
                        _ => return false,
                    }
                }
                if self.page == Page::Batch || self.lib.library_view {
                    let key = self.lib.field.clone();
                    if let Some((field, index)) = key.split_once(':') {
                        if let Ok(i) = index.parse::<usize>() {
                            self.lib.disc["items"][i][field] = value.into();
                            return true;
                        }
                    } else {
                        self.lib.disc[key.as_str()] = value.into();
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn focused_field_filter_and_limit(&self) -> (bool, Option<usize>) {
        if self.pb_open || self.hk_open || self.midi_open {
            return (false, None);
        }
        let digits_only = self.page == Page::Capture
            && matches!(
                self.cap_editing.as_str(),
                "pad_clip_window" | "cs_frame_rate" | "cs_bitrate"
            );
        let max_len = match self.page {
            Page::Details => Some(156),
            Page::Library if self.lib.convert_view => Some(1024),
            Page::Batch => Some(640),
            Page::Library if self.lib.library_view || self.lib.resync_view => Some(640),
            _ => None,
        };
        (digits_only, max_len)
    }

    /// Apply a `zwp_text_input_v3` `delete_surrounding_text` + `commit_string`
    /// batch atomically: delete `delete_before` bytes before the cursor and
    /// `delete_after` bytes after the cursor on valid UTF-8 boundaries, then
    /// insert `commit` at the resulting cursor position.
    #[allow(dead_code)]
    fn apply_wayland_text_commit(
        &mut self,
        delete_before: usize,
        delete_after: usize,
        commit: &str,
    ) {
        if delete_before == 0 && delete_after == 0 && commit.is_empty() {
            return;
        }
        let Some(field_id) = self.focused_text_field() else {
            return;
        };
        if self.page == Page::Restore
            && self.restore.restored
            && self.restore.editing.starts_with("vhs_")
        {
            self.restore_reset_working_from_loaded();
        }
        let current = self.cursor_value().to_owned();
        let (start, end) = if self.all {
            self.all = false;
            (0, current.len())
        } else {
            let cursor = self.text_cursor_byte();
            disc_library::text_input::surrounding_delete_range(
                &current,
                cursor,
                delete_before,
                delete_after,
            )
        };
        let (digits_only, max_len) = self.focused_field_filter_and_limit();
        let kept_len = start + (current.len() - end);
        let mut filtered = String::with_capacity(commit.len());
        for ch in commit.chars() {
            let allowed = if digits_only {
                ch.is_ascii_digit()
            } else {
                !ch.is_control()
            };
            if !allowed {
                continue;
            }
            if let Some(limit) = max_len {
                if kept_len + filtered.len() >= limit {
                    break;
                }
            }
            filtered.push(ch);
        }
        let mut updated = String::with_capacity(kept_len + filtered.len());
        updated.push_str(&current[..start]);
        updated.push_str(&filtered);
        let new_cursor = updated.len();
        updated.push_str(&current[end..]);
        if self.write_focused_text(updated) {
            let len = self.cursor_value().len();
            if new_cursor < len {
                self.text_cursor = Some((field_id, new_cursor));
            } else {
                self.text_cursor = None;
            }
        }
    }

    fn input_at_mid_cursor(&mut self, s: &str) {
        for ch in s.chars() {
            if ch == '\u{8}' {
                if self.all {
                    let len = self.cursor_value().len();
                    self.apply_wayland_text_commit(len, 0, "");
                } else {
                    let cur = self.text_cursor_byte();
                    if let Some(prev_ch) = self.cursor_value()[..cur].chars().next_back() {
                        self.apply_wayland_text_commit(prev_ch.len_utf8(), 0, "");
                    }
                }
            } else if !ch.is_control() {
                let mut buf = [0u8; 4];
                self.apply_wayland_text_commit(0, 0, ch.encode_utf8(&mut buf));
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn handle_wayland_text_commit_msg(&mut self, win: H, msg: &Msg) {
        if let Some(text) = wayland::take_commit(msg.hwnd) {
            if msg.hwnd == win && self.is_text_input_focused() {
                self.apply_wayland_text_commit(msg.wp, (msg.lp as u32) as usize, &text);
            }
        }
    }
}
