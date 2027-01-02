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
        let font_size = if h <= 20 { 11 } else { 12 };
        c.text(
            x + 8,
            y,
            (w - 16).max(20),
            h,
            if value.is_empty() { placeholder } else { value },
            font_size,
            false,
            if value.is_empty() { MUTED } else { WHITE },
            0,
        );
        if editing
            && !self.pb_open
            && !self.hk_open
            && (key != "capedit:" || (!self.is_professional() && !self.has_active_capture()))
        {
            self.record_text_caret(
                c,
                x,
                y,
                w,
                h,
                x + 8,
                y,
                (w - 16).max(20),
                h,
                value,
                font_size,
                false,
                false,
            );
        }
    }

    /// A compact button for the Capture monitor picker's 16–20px rows so
    /// labels fit crisply without vertical crowding or ellipsis clipping.
    fn cap_btn(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        key: &str,
        label: &str,
        style: i32,
    ) {
        let on = self.hit(c, x, y, w, h, key);
        let (mut bg, mut fg, mut edge) = match style {
            1 => (CYAN, DARK, CYAN),
            2 => (0x13303e, CYAN, 0x275567),
            3 => (PANEL, SOFT, PANEL),
            _ => (FIELD, WHITE, 0x2b4056),
        };
        if on {
            bg = mix(bg, 0x99fbff, 0.15);
            edge = CYAN;
        }
        if key.is_empty() {
            bg = 0x142031;
            fg = 0x72859b;
            edge = LINE;
        } else if self.locked(key) {
            bg = mix(bg, PANEL, 0.62);
            fg = if style == 2 { CYAN } else { MUTED };
            edge = if style == 2 { 0x275567 } else { LINE };
        }
        c.panel(x, y, w, h, 6, bg, edge);
        if label.starts_with('@') {
            c.icon(x + w / 2, y + h / 2, &label[1..], fg);
        } else {
            let font_size = if h <= 20 { 12 } else { 14 };
            c.center(x + 4, y, w - 8, h, label, font_size, true, fg);
        }
    }

    /// Render the capture monitor picker directly from the validated `.dzv3`
    /// declaration (`self.cap_picker_decl`): every section, label, placeholder,
    /// empty-state message, pagination page size, layout dimension, action
    /// binding, status readout, and live crop-overlay preview comes from the
    /// `.dzv3` object tree.
    fn draw_monitor_picker(&mut self, c: &mut Canvas, panel_x: i32, top: i32, lw: i32) {
        const PANEL_ID: &str = "decoration.disc-library.capture-monitor-picker.panel";
        const FOCUS_BOTH_ID: &str = "control.disc-library.capture-monitor-picker.focus-both";
        const DISPLAY_LIST_ID: &str = "control.disc-library.capture-monitor-picker.display-list";
        const SOURCE_LIST_ID: &str = "control.disc-library.capture-monitor-picker.source-list";
        const WIN_SEL_ID: &str = "control.disc-library.capture-monitor-picker.window-selector";
        const REGION_INPUT_ID: &str = "control.disc-library.capture-monitor-picker.region-input";
        const DPI_SWITCH_ID: &str = "control.disc-library.capture-monitor-picker.dpi-framing";
        const MODE_MANUAL_ID: &str = "control.disc-library.capture-monitor-picker.mode-manual";
        const MODE_AI_ID: &str = "control.disc-library.capture-monitor-picker.mode-ai";
        const ASSIST_TOGGLE_ID: &str = "control.disc-library.capture-monitor-picker.assist-toggle";
        const ASSIST_SHARE_ID: &str = "control.disc-library.capture-monitor-picker.assist-share";
        const OVERLAY_ID: &str = "overlays.disc-library.capture-monitor-picker.crop";
        const STATUS_ID: &str = "status.disc-library.capture-monitor-picker.state";

        let decl = self.cap_picker_decl.clone();
        let pad = decl.token(PANEL_ID, "inner_padding_dip", 16) as i32;
        let left_x = panel_x + pad;
        let left_w = decl.token(PANEL_ID, "left_column_width_dip", 244) as i32;
        let col_gap = decl.token(PANEL_ID, "column_gap_dip", 12) as i32;
        let right_x = left_x + left_w + col_gap;
        let right_w = (panel_x + lw - pad) - right_x;
        let row_h = decl.token(PANEL_ID, "row_height_dip", 16) as i32;
        let ctrl_h = decl.token(PANEL_ID, "control_height_dip", 18) as i32;
        let row_gap = decl.token(PANEL_ID, "row_gap_dip", 2) as i32;
        let preview_w = decl.token(PANEL_ID, "preview_width_dip", 96) as i32;
        let preview_h = decl.token(PANEL_ID, "preview_height_dip", 41) as i32;
        let content_groups: Vec<String> = decl
            .slot_children("content")
            .into_iter()
            .map(|n| n.id.clone())
            .collect();

        for group_id in content_groups {
            match group_id.as_str() {
                "content.disc-library.capture-monitor-picker.focus" => {
                    let Some(list_node) = decl.node(DISPLAY_LIST_ID) else {
                        continue;
                    };
                    let displays_per_page = list_node
                        .number("displays_per_page")
                        .unwrap_or(3)
                        .max(1) as usize;
                    let header_label = list_node.text("label").unwrap_or("Displays");
                    let both_node = decl.node(FOCUS_BOTH_ID);
                    let all_binding = both_node
                        .and_then(|n| n.text("binding"))
                        .or_else(|| list_node.text("all_binding"))
                        .unwrap_or("cap_mon_all");
                    let all_text = both_node
                        .and_then(|n| n.text("short_text"))
                        .or_else(|| list_node.text("all_text"))
                        .unwrap_or("All");
                    let all_w = decl.token(FOCUS_BOTH_ID, "minimum_width_dip", 38) as i32;
                    let prev_binding = list_node.text("prev_binding").unwrap_or("cap_mon_prev");
                    let next_binding = list_node.text("next_binding").unwrap_or("cap_mon_next");
                    let item_binding = list_node.text("binding").unwrap_or("cap_mon");
                    let empty_state = list_node
                        .text("empty_state")
                        .unwrap_or("No displays found. Press Refresh.");

                    let total_displays = self.cap_displays.len();
                    let display_pages = total_displays.div_ceil(displays_per_page).max(1);
                    if self.cap_display_page >= display_pages {
                        self.cap_display_page = display_pages - 1;
                    }
                    let all_selected = !self.cap_picks.is_empty()
                        && self.cap_picks.iter().all(|on| *on)
                        && self.cap_win_idx.is_none();
                    c.txt(left_x, top + 27, 64, header_label, 12, true, SOFT);
                    self.cap_btn(
                        c,
                        left_x + 68,
                        top + 26,
                        all_w,
                        row_h,
                        all_binding,
                        all_text,
                        if all_selected { 2 } else { 0 },
                    );
                    if total_displays > displays_per_page {
                        let page_text =
                            format!("{}/{}", self.cap_display_page + 1, display_pages);
                        self.cap_btn(
                            c,
                            left_x + left_w - 82,
                            top + 26,
                            20,
                            row_h,
                            prev_binding,
                            "<",
                            0,
                        );
                        c.txt(left_x + left_w - 58, top + 28, 34, &page_text, 11, false, MUTED);
                        self.cap_btn(
                            c,
                            left_x + left_w - 20,
                            top + 26,
                            20,
                            row_h,
                            next_binding,
                            ">",
                            0,
                        );
                    }

                    let start = self.cap_display_page * displays_per_page;
                    let end = (start + displays_per_page).min(total_displays);
                    let rows: Vec<(usize, String, bool)> = self.cap_displays[start..end]
                        .iter()
                        .map(|display| {
                            let (pw, ph) = display.physical_size(self.cap_dpi_framing);
                            let label: String = format!(
                                "D{} {} {}x{}",
                                display.index, display.name, pw, ph
                            )
                            .chars()
                            .take(30)
                            .collect();
                            let on = self.cap_picks.get(display.index).copied().unwrap_or(false);
                            (display.index, label, on)
                        })
                        .collect();
                    for (slot, (index, label, on)) in rows.iter().enumerate() {
                        let row_y = top + 44 + slot as i32 * (row_h + 1);
                        self.cap_btn(
                            c,
                            left_x,
                            row_y,
                            left_w,
                            row_h,
                            &format!("{item_binding}:{index}"),
                            label,
                            if *on { 2 } else { 0 },
                        );
                    }
                    if total_displays == 0 {
                        c.txt(left_x, top + 48, left_w, empty_state, 12, false, MUTED);
                    }
                }
                "content.disc-library.capture-monitor-picker.sources" => {
                    if let Some(src_node) = decl.node(SOURCE_LIST_ID) {
                        let sources_per_page = src_node
                            .number("sources_per_page")
                            .unwrap_or(4)
                            .max(1) as usize;
                        let src_label = src_node.text("label").unwrap_or("Capture source");
                        let prev_binding = src_node.text("prev_binding").unwrap_or("cap_src_prev");
                        let next_binding = src_node.text("next_binding").unwrap_or("cap_src_next");
                        let item_binding = src_node.text("binding").unwrap_or("cap_src");
                        let empty_state = src_node
                            .text("empty_state")
                            .unwrap_or("No capture sources. Press Refresh.");

                        let total_sources = self.cap_sources.len();
                        let src_pages = total_sources.div_ceil(sources_per_page).max(1);
                        if self.cap_src_page >= src_pages {
                            self.cap_src_page = src_pages - 1;
                        }
                        c.txt(left_x, top + 97, 110, src_label, 12, true, SOFT);
                        if total_sources > sources_per_page {
                            let page_text = format!("{}/{}", self.cap_src_page + 1, src_pages);
                            self.cap_btn(
                                c,
                                left_x + left_w - 82,
                                top + 96,
                                20,
                                row_h,
                                prev_binding,
                                "<",
                                0,
                            );
                            c.txt(left_x + left_w - 58, top + 98, 34, &page_text, 11, false, MUTED);
                            self.cap_btn(
                                c,
                                left_x + left_w - 20,
                                top + 96,
                                20,
                                row_h,
                                next_binding,
                                ">",
                                0,
                            );
                        }
                        let src_start = self.cap_src_page * sources_per_page;
                        let src_end = (src_start + sources_per_page).min(total_sources);
                        let visible_sources: Vec<(usize, String)> = self.cap_sources
                            [src_start..src_end]
                            .iter()
                            .enumerate()
                            .map(|(offset, src)| {
                                let idx = src_start + offset;
                                let label: String = src.label.chars().take(16).collect();
                                (idx, label)
                            })
                            .collect();
                        if visible_sources.is_empty() {
                            c.txt(left_x, top + 116, left_w, empty_state, 11, false, MUTED);
                        } else {
                            let btn_w = (left_w - 4) / 2;
                            for (slot, (idx, label)) in visible_sources.iter().enumerate() {
                                let col = (slot % 2) as i32;
                                let row = (slot / 2) as i32;
                                self.cap_btn(
                                    c,
                                    left_x + col * (btn_w + 4),
                                    top + 114 + row * (row_h + 1),
                                    btn_w,
                                    row_h,
                                    &format!("{item_binding}:{idx}"),
                                    label,
                                    if *idx == self.cap_idx { 2 } else { 0 },
                                );
                            }
                        }
                    }

                    if let Some(win_node) = decl.node(WIN_SEL_ID) {
                        let win_empty = win_node.text("empty_state").unwrap_or("No windows");
                        let toggle_binding = win_node.text("binding").unwrap_or("cap_win_toggle");
                        let prev_binding = win_node.text("prev_binding").unwrap_or("cap_win_prev");
                        let next_binding = win_node.text("next_binding").unwrap_or("cap_win_next");
                        let standing = self.cap_win_idx.unwrap_or(0);
                        let title: String = self
                            .cap_windows
                            .get(standing)
                            .map(|window| window.title.as_str())
                            .unwrap_or(win_empty)
                            .chars()
                            .take(30)
                            .collect();
                        let row_win = top + 26;
                        self.cap_btn(c, right_x, row_win, 24, ctrl_h, prev_binding, "@back", 0);
                        self.cap_btn(
                            c,
                            right_x + 28,
                            row_win,
                            right_w - 56,
                            ctrl_h,
                            toggle_binding,
                            &title,
                            if self.cap_win_idx.is_some() { 2 } else { 0 },
                        );
                        self.cap_btn(
                            c,
                            right_x + right_w - 24,
                            row_win,
                            24,
                            ctrl_h,
                            next_binding,
                            "@go",
                            0,
                        );
                    }
                }
                "content.disc-library.capture-monitor-picker.region" => {
                    let region_y = top + 26 + ctrl_h + row_gap;
                    let region = self.cap_region_text.clone();
                    let region_node = decl.node(REGION_INPUT_ID);
                    let region_binding = region_node
                        .and_then(|n| n.text("binding"))
                        .unwrap_or("capedit:region");
                    let region_hint = region_node
                        .and_then(|n| n.text("hint_text"))
                        .unwrap_or("Region (whole selection)");
                    let reset_node = decl.action_node("reset_crop");
                    let reset_binding = reset_node
                        .and_then(|n| n.text("binding"))
                        .unwrap_or("cap_region_clear");
                    let reset_label = reset_node
                        .and_then(|n| n.text("short_text").or_else(|| n.text("label")))
                        .unwrap_or("Reset");
                    let reset_w = reset_node
                        .map(|n| decl.token(&n.id, "minimum_width_dip", 50) as i32)
                        .unwrap_or(50);
                    self.cap_field(
                        c,
                        right_x,
                        region_y,
                        right_w - (reset_w + 4),
                        ctrl_h,
                        region_binding,
                        &region,
                        region_hint,
                    );
                    self.cap_btn(
                        c,
                        right_x + right_w - reset_w,
                        region_y,
                        reset_w,
                        ctrl_h,
                        reset_binding,
                        reset_label,
                        0,
                    );

                    let ai_y = region_y + ctrl_h + row_gap;
                    let accept_w = ((right_w - 8) * 36 / 100).max(118);
                    let side_w = (right_w - 8 - accept_w) / 2;
                    let apply_w = right_w - 8 - accept_w - side_w;
                    if let Some(detect_node) = decl.action_node("detect_crop") {
                        self.cap_btn(
                            c,
                            right_x,
                            ai_y,
                            side_w,
                            ctrl_h,
                            detect_node.text("binding").unwrap_or("cap_ai_detect"),
                            detect_node.text("label").unwrap_or("Detect crop"),
                            0,
                        );
                    }
                    if let Some(accept_node) = decl.action_node("accept_crop") {
                        self.cap_btn(
                            c,
                            right_x + side_w + 4,
                            ai_y,
                            accept_w,
                            ctrl_h,
                            accept_node.text("binding").unwrap_or("cap_ai_accept"),
                            accept_node.text("label").unwrap_or("Use proposed"),
                            0,
                        );
                    }
                    if let Some(apply_node) = decl.action_node("apply_crop") {
                        self.cap_btn(
                            c,
                            right_x + side_w + 4 + accept_w + 4,
                            ai_y,
                            apply_w,
                            ctrl_h,
                            apply_node.text("binding").unwrap_or("cap_crop_apply"),
                            apply_node.text("label").unwrap_or("Apply crop"),
                            if self.cap_picker.crop.is_some() { 2 } else { 0 },
                        );
                    }

                    let opts_y = ai_y + ctrl_h + row_gap;
                    let dpi_w = (decl.token(DPI_SWITCH_ID, "minimum_width_dip", 132) as i32).max(144);
                    let mode_w = (right_w - dpi_w - 8) / 2;
                    if let Some(dpi_node) = decl.node(DPI_SWITCH_ID) {
                        let dpi_label = if self.cap_dpi_framing {
                            dpi_node.text("on_state").unwrap_or("DPI framing: On")
                        } else {
                            dpi_node.text("off_state").unwrap_or("DPI framing: Off")
                        };
                        self.cap_btn(
                            c,
                            right_x,
                            opts_y,
                            dpi_w,
                            ctrl_h,
                            dpi_node.text("binding").unwrap_or("cap_dpi_framing"),
                            dpi_label,
                            if self.cap_dpi_framing { 2 } else { 0 },
                        );
                    }
                    if let Some(manual_node) = decl.node(MODE_MANUAL_ID) {
                        self.cap_btn(
                            c,
                            right_x + dpi_w + 4,
                            opts_y,
                            mode_w,
                            ctrl_h,
                            manual_node
                                .text("binding")
                                .unwrap_or("cap_region_mode:manual"),
                            manual_node.text("label").unwrap_or("Manual"),
                            if self.cap_region_mode == crate::capture_select::RegionMode::Manual {
                                2
                            } else {
                                0
                            },
                        );
                    }
                    if let Some(ai_node) = decl.node(MODE_AI_ID) {
                        self.cap_btn(
                            c,
                            right_x + dpi_w + 4 + mode_w + 4,
                            opts_y,
                            right_w - (dpi_w + 4 + mode_w + 4),
                            ctrl_h,
                            ai_node.text("binding").unwrap_or("cap_region_mode:ai"),
                            ai_node.text("label").unwrap_or("AI crop"),
                            if self.cap_region_mode == crate::capture_select::RegionMode::Ai {
                                2
                            } else {
                                0
                            },
                        );
                    }
                }
                "content.disc-library.capture-monitor-picker.overlay" => {
                    let overlay_y = top + 26 + (ctrl_h + row_gap) * 4;
                    let overlay_node = decl.node(OVERLAY_ID);
                    let overlay_binding = overlay_node
                        .and_then(|n| n.text("binding"))
                        .unwrap_or("cap_overlay_preview");
                    let drag_handles = overlay_node
                        .and_then(|n| n.number("drag_handles"))
                        .unwrap_or(8);
                    let hot = self.draw_crop_overlay_preview(
                        c,
                        right_x,
                        overlay_y,
                        preview_w,
                        preview_h,
                        overlay_binding,
                        drag_handles,
                    );

                    let status_x = right_x + preview_w + 8;
                    let status_w = (right_x + right_w - status_x).max(40);
                    let crop_line = self.cap_crop_line();
                    c.txt(status_x, overlay_y + 1, status_w, &crop_line, 11, false, SOFT);
                    let status_node = decl.node(STATUS_ID);
                    if !self.cap_ai_text.is_empty() {
                        c.txt(
                            status_x,
                            overlay_y + 15,
                            status_w,
                            &format!("Proposal {} · advisory", self.cap_ai_text),
                            10,
                            false,
                            AMBER,
                        );
                    } else if let Some(kb_hint) = status_node.and_then(|n| n.text("keyboard_hint"))
                    {
                        c.txt(status_x, overlay_y + 15, status_w, kb_hint, 10, false, MUTED);
                    }
                    if let Some(move_hint) = status_node.and_then(|n| n.text("move_hint")) {
                        c.txt(
                            status_x,
                            overlay_y + 28,
                            status_w,
                            move_hint,
                            10,
                            false,
                            if hot { CYAN } else { MUTED },
                        );
                    }
                }
                "content.disc-library.capture-monitor-picker.assist" => {
                    let assist_y = top + 149;
                    if let Some(assist_node) = decl.node(ASSIST_TOGGLE_ID) {
                        let assist_label = if self.cap_picker.assist {
                            assist_node.text("on_state").unwrap_or("Assisted bounds on")
                        } else {
                            assist_node.text("off_state").unwrap_or("Assisted bounds off")
                        };
                        self.cap_btn(
                            c,
                            left_x,
                            assist_y,
                            left_w,
                            ctrl_h,
                            "cap_assist_toggle",
                            assist_label,
                            if self.cap_picker.assist { 2 } else { 0 },
                        );
                    }
                    if let Some(share_node) = decl.node(ASSIST_SHARE_ID) {
                        let share_label = share_node.text("label").unwrap_or("Maximum share");
                        let min_share = share_node.number("minimum").unwrap_or(0).clamp(0, 100);
                        let max_share = share_node
                            .number("maximum")
                            .unwrap_or(50)
                            .clamp(min_share, 100);
                        let share_pct = self.cap_picker.max_shrink_percent;
                        c.text(right_x, assist_y, 108, ctrl_h, share_label, 11, true, SOFT, 0);
                        self.cap_btn(
                            c,
                            right_x + 112,
                            assist_y,
                            24,
                            ctrl_h,
                            "cap_assist_share_dec",
                            "-",
                            0,
                        );
                        c.panel(
                            right_x + 140,
                            assist_y,
                            46,
                            ctrl_h,
                            6,
                            FIELD,
                            if self.cap_picker.assist { 0x275567 } else { 0x30485e },
                        );
                        c.center(
                            right_x + 140,
                            assist_y,
                            46,
                            ctrl_h,
                            &format!("{share_pct}%"),
                            12,
                            true,
                            if self.cap_picker.assist { CYAN } else { WHITE },
                        );
                        self.cap_btn(
                            c,
                            right_x + 190,
                            assist_y,
                            24,
                            ctrl_h,
                            "cap_assist_share_inc",
                            "+",
                            0,
                        );
                        let hint_x = right_x + 220;
                        let hint_w = (right_x + right_w - hint_x).max(40);
                        c.text(
                            hint_x,
                            assist_y,
                            hint_w,
                            ctrl_h,
                            &format!("{min_share}–{max_share}% adviser cap"),
                            10,
                            false,
                            MUTED,
                            0,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    /// Draw the live crop overlay rectangle over the focused monitor/window
    /// preview as declared by `overlays.disc-library.capture-monitor-picker.crop`.
    fn draw_crop_overlay_preview(
        &mut self,
        c: &mut Canvas,
        px: i32,
        py: i32,
        pw: i32,
        ph: i32,
        binding: &str,
        drag_handles: i64,
    ) -> bool {
        let hot = self.hit(c, px, py, pw, ph, binding);
        c.panel(px, py, pw, ph, 6, DARK, if hot { CYAN } else { 0x30485e });

        let (vx, vy, vw, vh) = self.cap_overlay_virtual_bounds();
        let (ox, oy, draw_w, draw_h) = Self::cap_overlay_projection(px, py, pw, ph, vw, vh);
        let project = |rx: i32, ry: i32, rw: i32, rh: i32| -> (i32, i32, i32, i32) {
            let x0 = ox + (((rx - vx) as f64 / vw as f64) * draw_w as f64).round() as i32;
            let y0 = oy + (((ry - vy) as f64 / vh as f64) * draw_h as f64).round() as i32;
            let x1 = ox + ((((rx + rw) - vx) as f64 / vw as f64) * draw_w as f64).round() as i32;
            let y1 = oy + ((((ry + rh) - vy) as f64 / vh as f64) * draw_h as f64).round() as i32;
            let dx = x0.clamp(ox, (ox + draw_w - 2).max(ox));
            let dy = y0.clamp(oy, (oy + draw_h - 2).max(oy));
            let dw = (x1 - dx).max(2).min((ox + draw_w - dx).max(2));
            let dh = (y1 - dy).max(2).min((oy + draw_h - dy).max(2));
            (dx, dy, dw, dh)
        };

        let any_picked = self.cap_picks.iter().any(|on| *on);
        for display in &self.cap_displays {
            let b = display.physical_bounds(self.cap_dpi_framing);
            let (dx, dy, dw, dh) = project(b.x, b.y, b.width as i32, b.height as i32);
            let active = self.cap_win_idx.is_none()
                && (self.cap_picks.get(display.index).copied().unwrap_or(false)
                    || (!any_picked && (display.primary || display.index == 0)));
            c.panel(
                dx,
                dy,
                dw,
                dh,
                2,
                if active { 0x152c40 } else { 0x0b1724 },
                if active { SOFT } else { 0x2b4056 },
            );
        }

        let sel = self.cap_selection();
        let region = match crate::capture_select::parse_region(self.cap_region_text.trim()) {
            Ok(region) => Some(region),
            Err(_) => self
                .cap_picker
                .crop
                .map(|crop| (crop.left, crop.top, crop.width(), crop.height())),
        };
        if let Ok(resolved) = crate::capture_select::resolve_selection(
            &sel,
            &self.cap_displays,
            &self.cap_windows,
            region,
            self.cap_dpi_framing,
        ) {
            if self.cap_win_idx.is_some() || self.cap_displays.is_empty() {
                let (sx, sy, sw, sh) = project(
                    resolved.scope.x,
                    resolved.scope.y,
                    resolved.scope.width as i32,
                    resolved.scope.height as i32,
                );
                c.panel(sx, sy, sw, sh, 2, 0x152c40, SOFT);
            }

            if !self.cap_ai_text.trim().is_empty() {
                if let Ok((ax, ay, aw, ah)) =
                    crate::capture_select::parse_region(self.cap_ai_text.trim())
                {
                    let (adx, ady, adw, adh) = project(
                        resolved.scope.x + ax,
                        resolved.scope.y + ay,
                        aw as i32,
                        ah as i32,
                    );
                    c.panel(adx, ady, adw, adh, 2, mix(0x152c40, AMBER, 0.14), AMBER);
                }
            }

            let layout = self.cap_picker_layout();
            let overlay = self.cap_picker.crop.and_then(|crop| {
                crate::monitor_picker::crop_overlay(&layout, self.cap_picker.focus, &crop)
                    .ok()
            });
            let (gx, gy, gw, gh) = if let Some(crop) = overlay.filter(|_| region.is_none()) {
                (
                    resolved.scope.x + crop.left,
                    resolved.scope.y + crop.top,
                    crop.width() as i32,
                    crop.height() as i32,
                )
            } else {
                (
                    resolved.grab.x,
                    resolved.grab.y,
                    resolved.width as i32,
                    resolved.height as i32,
                )
            };
            let (cx, cy, cw, ch) = project(gx, gy, gw, gh);
            c.panel(cx, cy, cw, ch, 2, mix(0x152c40, CYAN, 0.24), CYAN);
            let x1 = cx + cw - 1;
            let y1 = cy + ch - 1;
            let xm = cx + cw / 2;
            let ym = cy + ch / 2;
            if drag_handles >= 4 {
                for (hx, hy) in [(cx, cy), (x1, cy), (cx, y1), (x1, y1)] {
                    c.dot(hx, hy, 1, CYAN);
                }
            }
            if drag_handles >= 8 && cw >= 6 && ch >= 6 {
                for (hx, hy) in [(xm, cy), (xm, y1), (cx, ym), (x1, ym)] {
                    c.dot(hx, hy, 1, CYAN);
                }
            }
        }
        hot
    }

    /// The physical crop the picker's selection, region, and DPI framing
    /// resolve to through `monitor_picker`, as the line under the controls.
    fn cap_crop_line(&self) -> String {
        let selection = self.cap_selection();
        let region = match crate::capture_select::parse_region(self.cap_region_text.trim()) {
            Ok(region) => Some(region),
            Err(_) => self.cap_picker.crop.map(|crop| {
                (crop.left, crop.top, crop.width(), crop.height())
            }),
        };
        let resolved = match crate::capture_select::resolve_selection(
            &selection,
            &self.cap_displays,
            &self.cap_windows,
            region,
            self.cap_dpi_framing,
        ) {
            Ok(resolved) => resolved,
            Err(e) => return e,
        };
        let layout = self.cap_picker_layout();
        let overlay = self.cap_picker.crop.and_then(|crop| {
            crate::monitor_picker::crop_overlay(&layout, self.cap_picker.focus, &crop).ok()
        });
        let owner = match &selection {
            crate::capture_select::SourceSelection::Monitor(index) => {
                self.cap_displays.get(*index)
            }
            crate::capture_select::SourceSelection::Monitors(indices) => {
                self.cap_displays.get(indices[0])
            }
            crate::capture_select::SourceSelection::DisplayId(id) => {
                self.cap_displays.iter().find(|d| d.matches_id(id))
            }
            crate::capture_select::SourceSelection::DisplayIds(ids) => ids
                .first()
                .and_then(|id| self.cap_displays.iter().find(|d| d.matches_id(id))),
            crate::capture_select::SourceSelection::Primary => self
                .cap_displays
                .iter()
                .find(|display| display.primary)
                .or_else(|| self.cap_displays.first()),
            crate::capture_select::SourceSelection::Window(id) => self
                .cap_windows
                .iter()
                .find(|window| window.id == *id)
                .and_then(|window| window.monitor_index)
                .and_then(|index| self.cap_displays.get(index))
                .or_else(|| self.cap_displays.first()),
            crate::capture_select::SourceSelection::Auto
            | crate::capture_select::SourceSelection::All => self
                .cap_displays
                .iter()
                .find(|display| display.primary)
                .or_else(|| self.cap_displays.first()),
        };
        let scale = owner
            .map(|display| {
                if self.cap_dpi_framing && display.bounds_are_logical {
                    display.scale_percent.max(1)
                } else {
                    100
                }
            })
            .unwrap_or(100);
        let mode_label = self.cap_region_mode.as_str();
        let (w, h, x, y) = if let Some(crop) = overlay.filter(|_| region.is_none()) {
            (crop.width(), crop.height(), resolved.scope.x + crop.left, resolved.scope.y + crop.top)
        } else {
            (resolved.width, resolved.height, resolved.grab.x, resolved.grab.y)
        };
        let (effective_method, method_fallback) = self
            .cap_window_method
            .resolve_for_target(selection.is_window());
        if method_fallback.is_some() {
            format!(
                "Crop {w}x{h} at {x},{y} · {scale}% · {mode_label} · {} -> {}",
                self.cap_window_method.label(),
                effective_method.label()
            )
        } else {
            format!("Crop {w}x{h} at {x},{y} · {scale}% · {mode_label}")
        }
    }

    fn draw_capture_performance(&self, c: &mut Canvas, x: i32, y: i32, width: i32) {
        let Some(status) = crate::capture_performance::live_status() else { return };
        if status["enabled"] != true {
            c.txt(x, y, width, "Performance monitoring is off", 11, false, MUTED);
            return;
        }
        let sample = &status["latest"];
        if sample.is_null() {
            c.txt(x, y, width, "Waiting for the first frame", 11, false, MUTED);
            return;
        }
        let metric = |name: &str, decimals: usize| {
            sample[name].as_f64().map_or_else(|| "–".to_owned(), |v| format!("{v:.decimals$}"))
        };
        let loads = format!("CPU {}%   RAM {}%", metric("cpu_load_percent", 0), metric("memory_load_percent", 0));
        let timings = format!("Render {}   Encode {}   Lag {} ms",
            metric("render_ms", 1), metric("encoder_ms", 1), metric("write_lag_ms", 1));
        let losses = format!("Drops {}   Underruns {}", status["dropped_frames"], status["audio_underruns"]);
        let active = status["warnings"]["active"].as_array().map(Vec::as_slice).unwrap_or_default();
        let critical = active.iter().any(|warning| warning["severity"] == "critical");
        let level = if critical { "Critical" } else { "Warning" };
        let color = if critical { RED } else { AMBER };
        let names = active.iter().map(|warning| match warning["metric"].as_str() {
            Some("cpu_load_percent") => "CPU",
            Some("memory_load_percent") => "RAM",
            Some("render_ms") => "render",
            Some("encoder_ms") => "encode",
            Some("write_lag_ms") => "write lag",
            Some("dropped_frames") => "drops",
            Some("audio_underruns") => "audio",
            _ => "capture",
        }).collect::<Vec<_>>().join(", ");
        let (line, alert) = if width >= 540 {
            (format!("{loads}    {timings}    {losses}"), String::new())
        } else {
            (format!("{loads}   {timings}"), losses)
        };
        c.txt(x, y, width, &line, 10, false, SOFT);
        if active.is_empty() {
            c.txt(x, y + 14, width, &format!("Monitoring   {alert}"), 10, false, MUTED);
        } else {
            c.txt(x, y + 14, width, &format!("{level} · {names}   {alert}"), 10, true, color);
        }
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
        let bar_y = 52;
        c.txt(left, bar_y + 4, 140, "Standard Auto", 16, true, WHITE);
        c.txt(
            left + 132,
            bar_y + 7,
            (full_w - 332).max(160),
            if self.capture_details { self.mode_hint() } else { "Save a family movie or record what you play." },
            12,
            false,
            SOFT,
        );
        self.btn(c, w - left - 186, bar_y + 2, 102, 26, "apply", if active > 0 { "Job running" } else { design::APPLY }, 1);
        self.btn(c, w - left - 78, bar_y + 2, 78, 26, "reset", "Reset", 0);

        // Top row: Declarative Capture Monitor Picker (left) + Recording Settings Standard MP4 (right).
        let top = 82;
        let top_h = if self.has_active_capture() { 264 } else { 232 };
        let gap = 10;
        let lw = ((full_w - gap) * 56) / 100;
        let rx = left + lw + gap;
        let rw = full_w - lw - gap;
        let pad = self
            .cap_picker_decl
            .token("decoration.disc-library.capture-monitor-picker.panel", "inner_padding_dip", 16)
            as i32;
        let left_x = left + pad;

        let picker_title = self.cap_picker_decl.title.clone();
        let _ = c.dock_pane(left, top, lw, top_h, &picker_title, "", SOFT);
        let (refresh_binding, refresh_label, refresh_w, refresh_h) = self
            .cap_picker_decl
            .action_node("refresh_sources")
            .map(|n| {
                (
                    n.text("binding").unwrap_or("capture_refresh").to_owned(),
                    n.text("label").unwrap_or("Refresh").to_owned(),
                    self.cap_picker_decl
                        .token(&n.id, "minimum_width_dip", 76) as i32,
                    self.cap_picker_decl
                        .token(&n.id, "minimum_height_dip", 20) as i32,
                )
            })
            .unwrap_or_else(|| ("capture_refresh".to_owned(), "Refresh".to_owned(), 76, 20));
        self.cap_btn(
            c,
            left + lw - pad - refresh_w,
            top + 2,
            refresh_w,
            refresh_h,
            &refresh_binding,
            &refresh_label,
            0,
        );
        self.draw_monitor_picker(c, left, top, lw);

        // Capture-engine mode: what the recording engine follows.
        c.txt(left_x, top + 172, 64, "Mode", 12, true, SOFT);
        for (i, engine_mode) in crate::capture::CaptureMode::all().into_iter().enumerate() {
            self.cap_btn(
                c,
                left_x + 70 + i as i32 * 146,
                top + 170,
                140,
                18,
                &format!("cap_mode:{}", engine_mode.label().to_lowercase()),
                engine_mode.label(),
                if self.cap_mode == engine_mode { 2 } else { 0 },
            );
        }

        c.txt(left_x, top + 192, 40, "Title", 12, true, SOFT);
        let title = self.cap_title.clone();
        let inner_w = lw - pad * 2;
        let cursor_node = self
            .cap_picker_decl
            .node("control.disc-library.capture-monitor-picker.capture-cursor");
        let cursor_binding = cursor_node
            .and_then(|n| n.text("binding"))
            .unwrap_or("cap_capture_cursor")
            .to_owned();
        let cursor_label = if self.cap_capture_cursor {
            cursor_node
                .and_then(|n| n.text("on_state"))
                .unwrap_or("Pointer: On")
                .to_owned()
        } else {
            cursor_node
                .and_then(|n| n.text("off_state"))
                .unwrap_or("Pointer: Off")
                .to_owned()
        };
        let method_binding = self
            .cap_picker_decl
            .node("control.disc-library.capture-monitor-picker.window-method")
            .and_then(|n| n.text("binding"))
            .unwrap_or("cap_window_method")
            .to_owned();
        let cursor_w = 78;
        let title_w = ((inner_w * 28) / 100).clamp(108, 220);
        let title_x = left_x + 42;
        self.cap_field(
            c,
            title_x,
            top + 190,
            title_w,
            18,
            "capedit:",
            &title,
            "Stream Capture",
        );
        let method_x = title_x + title_w + 6;
        let cursor_x = left_x + inner_w - cursor_w;
        let method_total_w = (cursor_x - method_x - 4).max(80);
        let methods = disc_os_ffi::capture_devices::WindowCaptureMethod::available_for_platform();
        let seg_count = methods.len().max(1) as i32;
        let seg_gap = 2;
        let seg_w = ((method_total_w - seg_gap * (seg_count - 1)) / seg_count).max(24);
        let compact_labels = seg_w < 54;
        for (i, &method) in methods.iter().enumerate() {
            let sx = method_x + i as i32 * (seg_w + seg_gap);
            let sw = if i + 1 == methods.len() {
                (method_x + method_total_w - sx).max(20)
            } else {
                seg_w
            };
            let lbl = if compact_labels {
                match method {
                    disc_os_ffi::capture_devices::WindowCaptureMethod::Auto => "Auto",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::Wgc => "WGC",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::DxgiDwm => "DXGI",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::BitBlt => "Blt",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::PrintWindow => "Prt",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::X11XImage => "X11",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::X11Composite => "Comp",
                    disc_os_ffi::capture_devices::WindowCaptureMethod::WaylandPipeWire => "PW",
                }
            } else {
                method.label()
            };
            self.cap_btn(
                c,
                sx,
                top + 190,
                sw,
                18,
                &format!("{method_binding}:{}", method.as_str()),
                lbl,
                if self.cap_window_method == method { 2 } else { 0 },
            );
        }
        self.cap_btn(
            c,
            cursor_x,
            top + 190,
            cursor_w,
            18,
            &cursor_binding,
            &cursor_label,
            if self.cap_capture_cursor { 2 } else { 0 },
        );

        c.txt(left_x, top + 212, 64, "Library", 12, true, SOFT);
        self.cap_btn(
            c,
            left_x + 70,
            top + 210,
            78,
            18,
            "cap_cat:movie",
            "Movies",
            if !self.cap_is_tv { 2 } else { 0 },
        );
        self.cap_btn(
            c,
            left_x + 152,
            top + 210,
            88,
            18,
            "cap_cat:tv",
            "TV Shows",
            if self.cap_is_tv { 2 } else { 0 },
        );

        let active_capture = self.active_capture();
        let capture_pause = active_capture.as_ref().and_then(|cap| cap.pause.clone());
        let capture_paused = capture_pause
            .as_ref()
            .is_some_and(|status| status.state == crate::recording_pause::PauseState::Paused);
        let status_line = if let Some(ref cap) = active_capture {
            let secs = capture_pause
                .as_ref()
                .map(|status| status.recorded_duration.as_secs())
                .unwrap_or_else(|| cap.elapsed.as_secs());
            let frames = cap.frames;
            if frames == 0 {
                "Waiting for playback or sound".to_owned()
            } else if capture_paused {
                let paused = capture_pause
                    .as_ref()
                    .map(|status| crate::recording_pause::format_clock(status.paused_duration))
                    .unwrap_or_else(|| "00:00".into());
                format!(
                    "Paused {paused}  ({frames} frames, recorded {:02}:{:02})",
                    secs / 60,
                    secs % 60
                )
            } else {
                format!("Recording {:02}:{:02}  ({frames} frames)", secs / 60, secs % 60)
            }
        } else {
            let target_dir = self.capture_output_dir();
            format!("Folder: {}", target_dir.display())
        };
        let start_w = 136;
        let start_x = left + lw - pad - start_w;
        let pause_w = 84;
        let pause_gap = 6;
        let pause_x = if active_capture.is_some() {
            start_x - pause_gap - pause_w
        } else {
            start_x
        };
        c.txt(
            left_x + 246,
            top + 213,
            (pause_x - pause_gap - (left_x + 246)).max(40),
            &status_line,
            11,
            false,
            SOFT,
        );
        if active_capture.is_some() {
            self.cap_btn(
                c,
                pause_x,
                top + 210,
                pause_w,
                18,
                "capture_pause_toggle",
                if capture_paused { "Resume" } else { "Pause" },
                if capture_paused { 2 } else { 0 },
            );
        }
        self.cap_btn(
            c,
            start_x,
            top + 210,
            start_w,
            18,
            "capture_toggle",
            if active_capture.is_some() { "Stop capture" } else { "Start capture" },
            if active_capture.is_some() { 4 } else { 1 },
        );

        if active_capture.is_some() {
            self.draw_capture_performance(c, left_x, top + 234, lw - pad * 2);
        }

        if !self.capture_details {
            self.draw_guided(c, rx, top, rw, top_h);
        } else {
            // Right top pane: Recording Settings (Standard MP4 default, zero text overlap).
            let active_basic_container = self
                .studio_settings
                .get_text("output.container")
                .unwrap_or_else(|_| "mp4".into());
            let basic_badge = if active_basic_container == "mp4" {
                "STANDARD MP4".to_owned()
            } else {
                active_basic_container.replace('_', " ").to_uppercase()
            };
            let rbody_y = c.dock_pane(
                rx,
                top,
                rw,
                top_h,
                "RECORDING SETTINGS · STANDARD MODE",
                &basic_badge,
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
            let btn_container_lbl = active_basic_container.replace('_', " ").to_uppercase();
            self.btn(c, rix + 332, rbody_y + 22, (riw - 332).max(66), 26, "capcontainer:mp4", &btn_container_lbl, 2);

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
                riw - 124,
                "Professional Mode has more recording controls.",
                11,
                false,
                MUTED,
            );

            self.btn(c, rx + rw - 126, top + top_h - 34, 114, 26, "guided:details", "Standard Auto", 2);
        }

        // Middle row: Capture Studio, Audio Mastering, and Macro Pad dock panes.
        let strip_y = h - 178;
        let ws_y = top + top_h + 8;
        let ws_h = (strip_y - ws_y - 8).max(206);
        let avail_w = full_w - 2 * gap;
        let cs_w = (avail_w * 42) / 100;
        let am_x = left + cs_w + gap;
        let am_w = (avail_w * 28) / 100;
        let pad_x = am_x + am_w + gap;
        let pad_w = full_w - cs_w - am_w - 2 * gap;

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
        let cs_recording = active_capture.is_some();
        let cs_streaming = self.capture_studio.streaming();
        let cs_frame_rate = self.capture_studio.frame_rate();
        let cs_bitrate = self.capture_studio.bitrate_kbps();

        let cs_mode_full = if cs_mode == crate::capture_studio_widgets::ProductMode::Professional {
            "Professional Mode"
        } else {
            "Standard Mode"
        };
        let cs_pause = active_capture.as_ref().and_then(|cap| cap.pause.clone());
        let cs_paused = cs_pause
            .as_ref()
            .is_some_and(|status| status.state == crate::recording_pause::PauseState::Paused);
        let cs_badge = if active_capture.as_ref().is_some_and(|cap| cap.frames == 0) {
            "WAITING"
        } else if cs_paused {
            "PAUSED"
        } else if cs_recording {
            "REC"
        } else if cs_streaming {
            "STREAM"
        } else {
            cs_mode_full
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
        let mode_w = 136;
        let mode_x = cs_ix + cs_iw - mode_w;
        self.btn(
            c,
            mode_x,
            cs_body + 6,
            mode_w,
            24,
            "cs_mode",
            cs_mode_full,
            if cs_mode == crate::capture_studio_widgets::ProductMode::Professional { 2 } else { 0 },
        );
        // The control surface drives the studio the transport drives, so it
        // opens from the capture studio beside the source picker.
        let midi_x = mode_x - 8 - 118;
        self.btn(
            c,
            midi_x,
            cs_body + 6,
            118,
            24,
            "cap_midi_open",
            "MIDI Control",
            if self.midi_bindings.is_empty() { 0 } else { 2 },
        );
        c.txt(
            cs_ix + 136,
            cs_body + 10,
            (midi_x - (cs_ix + 142)).max(40),
            &format!("{cs_sel_name} · {cs_count} sources"),
            12,
            false,
            SOFT,
        );

        if self.capture_details {
            // Rate / Bitrate / CFR / Multi-audio / Web page source row
            let fy = cs_body + 38;
            let mut fx = cs_ix;
            for field in crate::capture_studio_widgets::CAPTURE_STUDIO_FIELDS.iter().copied() {
                if field == "web_page_url" || field == "slideshow_deck" {
                    continue;
                }
                let buf: String = match field {
                    "frame_rate" => self.cs_frame_rate_buf.clone(),
                    "bitrate" => self.cs_bitrate_buf.clone(),
                    _ => String::new(),
                };
                let (placeholder, fw) = match field {
                    "frame_rate" => ("30 fps", 60),
                    "bitrate" => ("8000 kbps", 76),
                    _ => ("", 60),
                };
                self.cap_field(c, fx, fy, fw, 26, &format!("capedit:cs_{field}"), &buf, placeholder);
                fx += fw + 6;
            }
            self.btn(c, fx, fy, 44, 26, "cs_cfr", "CFR", if cs_cfr { 2 } else { 0 });
            fx += 50;
            self.btn(c, fx, fy, 80, 26, "cs_multi", "Multi audio", if cs_multi { 2 } else { 0 });
            fx += 86;
            if self.capture_studio.selected_source().kind
                == crate::capture_studio_widgets::SourceKind::Slideshow
            {
                let set_w = 36;
                let del_w = 42;
                let deck_w = (cs_ix + cs_iw - fx - set_w - del_w - 6).max(64);
                let deck_buf = self.cs_slideshow_deck_buf.clone();
                self.cap_field(
                    c,
                    fx,
                    fy,
                    deck_w,
                    26,
                    "capedit:cs_slideshow_deck",
                    &deck_buf,
                    "Deck name or folder",
                );
                let bx = fx + deck_w + 3;
                self.btn(c, bx, fy, set_w, 26, "cs_slideshow_apply", "Set", 2);
                self.btn(c, bx + set_w + 3, fy, del_w, 26, "cs_slideshow_delete", "Del", 0);
            } else {
                let set_w = 40;
                let url_w = (cs_ix + cs_iw - fx - set_w - 4).max(76);
                let web_buf = self.cs_web_page_url_buf.clone();
                self.cap_field(
                    c,
                    fx,
                    fy,
                    url_w,
                    26,
                    "capedit:cs_web_page_url",
                    &web_buf,
                    "Web page URL / path",
                );
                self.btn(
                    c,
                    fx + url_w + 4,
                    fy,
                    set_w,
                    26,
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
            }

            // Codec & Transition segmented tracks (plus live slideshow stepping when Slideshow is selected)
            let ey = cs_body + 72;
            if self.capture_studio.selected_source().kind
                == crate::capture_studio_widgets::SourceKind::Slideshow
            {
                let nav_w = 22;
                let pause_w = 38;
                let idx_w = 38;
                let go_w = 34;
                let slide_ctrl_w = nav_w * 2 + pause_w + idx_w + go_w + 12;
                let codec_w = 156;
                let trans_x = cs_ix + codec_w + 6;
                let trans_w = (cs_iw - codec_w - slide_ctrl_w - 12).max(120);
                self.seg_row(
                    c,
                    cs_ix,
                    ey,
                    codec_w,
                    26,
                    &[
                        ("cs_codec:h264", "H.264", cs_codec == crate::capture_studio_widgets::VideoCodec::H264),
                        ("cs_codec:hevc", "HEVC", cs_codec == crate::capture_studio_widgets::VideoCodec::Hevc),
                        ("cs_codec:av1", "AV1", cs_codec == crate::capture_studio_widgets::VideoCodec::Av1),
                    ],
                );
                self.seg_row(
                    c,
                    trans_x,
                    ey,
                    trans_w,
                    26,
                    &[
                        ("cs_transition:cut", "Cut", cs_transition == crate::capture_studio_widgets::SceneTransition::Cut),
                        ("cs_transition:fade", "Fade", cs_transition == crate::capture_studio_widgets::SceneTransition::Fade),
                        ("cs_transition:swipe", "Swipe", cs_transition == crate::capture_studio_widgets::SceneTransition::Swipe),
                        ("cs_transition:luma_wipe", "Luma", cs_transition == crate::capture_studio_widgets::SceneTransition::LumaWipe),
                        ("cfg:transitions", "More…", matches!(cs_transition, crate::capture_studio_widgets::SceneTransition::Slide
                            | crate::capture_studio_widgets::SceneTransition::Stinger
                            | crate::capture_studio_widgets::SceneTransition::FadeToColor)),
                    ],
                );
                let paused = crate::screen_capture::studio::slideshow::live_control(
                    self.capture_studio.slideshow_deck().trim(),
                )
                .is_some_and(|ctrl| ctrl.status().paused);
                let goto_buf = self.cs_slideshow_goto_buf.clone();
                let mut sx = trans_x + trans_w + 6;
                self.btn(c, sx, ey, nav_w, 26, "cs_slideshow_prev", "<", 0);
                sx += nav_w + 3;
                self.btn(
                    c,
                    sx,
                    ey,
                    pause_w,
                    26,
                    "cs_slideshow_pause",
                    if paused { "Play" } else { "Hold" },
                    if paused { 2 } else { 0 },
                );
                sx += pause_w + 3;
                self.btn(c, sx, ey, nav_w, 26, "cs_slideshow_next", ">", 0);
                sx += nav_w + 3;
                self.cap_field(
                    c,
                    sx,
                    ey,
                    idx_w,
                    26,
                    "capedit:cs_slideshow_goto",
                    &goto_buf,
                    "Idx",
                );
                sx += idx_w + 3;
                self.btn(c, sx, ey, go_w, 26, "cs_slideshow_goto", "Go", 0);
            } else {
                self.seg_row(
                    c,
                    cs_ix,
                    ey,
                    192,
                    26,
                    &[
                        ("cs_codec:h264", "H.264", cs_codec == crate::capture_studio_widgets::VideoCodec::H264),
                        ("cs_codec:hevc", "HEVC", cs_codec == crate::capture_studio_widgets::VideoCodec::Hevc),
                        ("cs_codec:av1", "AV1", cs_codec == crate::capture_studio_widgets::VideoCodec::Av1),
                    ],
                );
                self.seg_row(
                    c,
                    cs_ix + 202,
                    ey,
                    (cs_iw - 202).max(160),
                    26,
                    &[
                        ("cs_transition:cut", "Cut", cs_transition == crate::capture_studio_widgets::SceneTransition::Cut),
                        ("cs_transition:fade", "Fade", cs_transition == crate::capture_studio_widgets::SceneTransition::Fade),
                        ("cs_transition:swipe", "Swipe", cs_transition == crate::capture_studio_widgets::SceneTransition::Swipe),
                        ("cs_transition:luma_wipe", "Luma", cs_transition == crate::capture_studio_widgets::SceneTransition::LumaWipe),
                        ("cfg:transitions", "More…", matches!(cs_transition, crate::capture_studio_widgets::SceneTransition::Slide
                            | crate::capture_studio_widgets::SceneTransition::Stinger
                            | crate::capture_studio_widgets::SceneTransition::FadeToColor)),
                    ],
                );
            }

        } else if self.capture_studio.selected_source().kind
            == crate::capture_studio_widgets::SourceKind::Slideshow
        {
            let fy = cs_body + 38;
            let set_w = 52;
            let del_w = 60;
            let deck_w = (cs_iw - set_w - del_w - 12).max(80);
            let deck_buf = self.cs_slideshow_deck_buf.clone();
            self.cap_field(
                c,
                cs_ix,
                fy,
                deck_w,
                26,
                "capedit:cs_slideshow_deck",
                &deck_buf,
                "Deck name or picture folder",
            );
            self.btn(
                c,
                cs_ix + deck_w + 6,
                fy,
                set_w,
                26,
                "cs_slideshow_apply",
                "Set",
                2,
            );
            self.btn(
                c,
                cs_ix + deck_w + set_w + 12,
                fy,
                del_w,
                26,
                "cs_slideshow_delete",
                "Delete",
                0,
            );
            let by = cs_body + 72;
            let idx_w = 50;
            let goto_w = 50;
            let goto_total = idx_w + goto_w + 12;
            let nav_total = (cs_iw - goto_total).max(160);
            let bw = (nav_total - 12) / 3;
            let paused = crate::screen_capture::studio::slideshow::live_control(
                self.capture_studio.slideshow_deck().trim(),
            )
            .is_some_and(|ctrl| ctrl.status().paused);
            let goto_buf = self.cs_slideshow_goto_buf.clone();
            self.btn(c, cs_ix, by, bw, 26, "cs_slideshow_prev", "Previous", 0);
            self.btn(
                c,
                cs_ix + bw + 6,
                by,
                bw,
                26,
                "cs_slideshow_pause",
                if paused { "Resume" } else { "Pause" },
                if paused { 2 } else { 0 },
            );
            let next_x = cs_ix + (bw + 6) * 2;
            let next_w = nav_total - (bw + 6) * 2;
            self.btn(c, next_x, by, next_w, 26, "cs_slideshow_next", "Next", 0);
            let idx_x = cs_ix + nav_total + 6;
            self.cap_field(
                c,
                idx_x,
                by,
                idx_w,
                26,
                "capedit:cs_slideshow_goto",
                &goto_buf,
                "Idx",
            );
            self.btn(
                c,
                idx_x + idx_w + 6,
                by,
                cs_ix + cs_iw - (idx_x + idx_w + 6),
                26,
                "cs_slideshow_goto",
                "Goto",
                0,
            );
        } else if self.capture_studio.selected_source().kind
            == crate::capture_studio_widgets::SourceKind::WebPage
        {
            let fy = cs_body + 38;
            let set_w = 56;
            let url_w = (cs_iw - set_w - 6).max(80);
            let web_buf = self.cs_web_page_url_buf.clone();
            self.cap_field(
                c,
                cs_ix,
                fy,
                url_w,
                26,
                "capedit:cs_web_page_url",
                &web_buf,
                "Web page URL / path",
            );
            self.btn(
                c,
                cs_ix + url_w + 6,
                fy,
                set_w,
                26,
                "cs_web_page_apply",
                "Set",
                2,
            );
            c.txt(
                cs_ix,
                cs_body + 74,
                cs_iw,
                "Enter a local HTML document, image, or http(s) URL, then press Set.",
                11,
                false,
                SOFT,
            );
        } else {
            self.draw_automation(c, cs_ix, cs_body + 38, cs_iw, 3);
        }
        // Transport row
        let ty = cs_body + 106;
        let tbw = (cs_iw - 24) / 4;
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
        let cs_pause_label = if cs_paused {
            format!(
                "Resume ({})",
                cs_pause
                    .as_ref()
                    .map(|status| crate::recording_pause::format_clock(status.paused_duration))
                    .unwrap_or_else(|| "00:00".into())
            )
        } else {
            "Pause".to_string()
        };
        self.btn(
            c,
            cs_ix + tbw + 8,
            ty,
            tbw,
            28,
            "capture_pause_toggle",
            &cs_pause_label,
            if cs_paused { 2 } else { 0 },
        );
        self.btn(
            c,
            cs_ix + (tbw + 8) * 2,
            ty,
            tbw,
            28,
            "cs_stream",
            if cs_streaming { "Stop stream" } else { "Stream" },
            if cs_streaming { 4 } else { 0 },
        );
        self.btn(c, cs_ix + (tbw + 8) * 3, ty, tbw, 28, "cs_clip", "Save clip", 0);

        let cs_clip_note = self.capture_studio_clip_note();
        let detail = if self.capture_details {
            format!(
                "{} · {} fps · {} kbps · {} s replay · {} tracks · {}",
                cs_codec.label().to_uppercase(),
                cs_frame_rate,
                cs_bitrate,
                cs_retention,
                cs_track_count,
                cs_clip_note
            )
        } else {
            format!("Replay · {cs_retention} seconds · {cs_clip_note}")
        };
        c.txt(cs_ix, ws_y + ws_h - 20, cs_iw, &detail, 11, false, MUTED);

        // Center middle pane: Audio Mastering.
        let am_fmt_label = if self.audio_mastering.output_format() == "auto" {
            "AUTO".to_owned()
        } else {
            self.audio_mastering.output_format().to_ascii_uppercase()
        };
        let am_body = c.dock_pane(
            am_x,
            ws_y,
            am_w,
            ws_h,
            "AUDIO MASTERING",
            &am_fmt_label,
            CYAN,
        );
        let am_ix = am_x + 10;
        let am_iw = (am_w - 20).max(200);
        let am_load_w = 56;
        let am_src_w = (am_iw - am_load_w - 6).max(60);
        let am_source_buf = self.am_source_buf.clone();
        self.cap_field(
            c,
            am_ix,
            am_body + 6,
            am_src_w,
            24,
            "capedit:am_source",
            &am_source_buf,
            "soundtrack.flac",
        );
        self.btn(
            c,
            am_ix + am_iw - am_load_w,
            am_body + 6,
            am_load_w,
            24,
            "am_load",
            "Load",
            0,
        );
        let cur_arr = self.audio_mastering.arrangement_name();
        self.seg_row(
            c,
            am_ix,
            am_body + 36,
            am_iw,
            24,
            &[
                ("am_arrangement:source", "Src", cur_arr == "source"),
                ("am_arrangement:mono", "Mono", cur_arr == "mono"),
                ("am_arrangement:stereo", "Ster", cur_arr == "stereo"),
                ("am_arrangement:surround_five", "5ch", cur_arr == "surround_five"),
                ("am_arrangement:surround_seven", "7ch", cur_arr == "surround_seven"),
            ],
        );
        let cur_lfr = self.audio_mastering.low_frequency_name();
        self.seg_row(
            c,
            am_ix,
            am_body + 66,
            am_iw,
            24,
            &[
                ("am_low_frequency:drop", "Drop", cur_lfr == "drop"),
                ("am_low_frequency:to_surround", "To surr", cur_lfr == "to_surround"),
                ("am_low_frequency:to_front", "To front", cur_lfr == "to_front"),
            ],
        );
        let am_target_buf = self.am_target_buf.clone();
        self.cap_field(
            c,
            am_ix,
            am_body + 96,
            60,
            24,
            "capedit:am_target",
            &am_target_buf,
            "-16",
        );
        self.btn(c, am_ix + 64, am_body + 96, 40, 24, "am_target_set", "Set", 0);
        let am_fmt_btn = if self.audio_mastering.output_format() == "auto" {
            "Auto".to_owned()
        } else {
            self.audio_mastering.output_format().to_ascii_uppercase()
        };
        self.btn(
            c,
            am_ix + 108,
            am_body + 96,
            64,
            24,
            "am_format",
            &am_fmt_btn,
            if self.audio_mastering.output_format() != "auto" {
                2
            } else {
                0
            },
        );
        self.btn(
            c,
            am_ix + 176,
            am_body + 96,
            (am_iw - 176).max(24),
            24,
            "am_export",
            "Export",
            0,
        );
        let am_bw = ((am_iw - 12) / 3).max(24);
        self.btn(c, am_ix, am_body + 126, am_bw, 26, "am_measure", "Measure", 0);
        self.btn(
            c,
            am_ix + am_bw + 6,
            am_body + 126,
            am_bw,
            26,
            "am_master",
            "Master",
            2,
        );
        self.btn(
            c,
            am_ix + (am_bw + 6) * 2,
            am_body + 126,
            (am_iw - (am_bw + 6) * 2).max(24),
            26,
            "am_save",
            "Save",
            0,
        );
        let am_status = self
            .audio_mastering
            .status_lines()
            .first()
            .cloned()
            .unwrap_or_default();
        c.txt(
            am_ix,
            ws_y + ws_h - 20,
            am_iw,
            &am_status,
            11,
            false,
            SOFT,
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
        self.toggle(
            c,
            x1 + 12,
            b1,
            iw1,
            "capautorec",
            "Record while streaming",
            self.studio_settings
                .get_bool("studio.auto_record_when_streaming")
                .unwrap_or(false),
        );
        self.toggle(
            c,
            x1 + 12,
            b1 + 30,
            iw1,
            "auto",
            design::AUTO_START_ON_INSERT,
            self.edit.auto,
        );
        self.toggle(
            c,
            x1 + 12,
            b1 + 60,
            iw1,
            "eject",
            if self.edit.queen { "Eject after saving" } else { design::EJECT_AFTER_READING },
            self.edit.eject,
        );
        let half1 = (iw1 - 6) / 2;
        // Match the adjacent assistance segment height of 26 logical pixels.
        // Three App::toggle rows of 30 put this row at 90. The pane uses
        // 12-pixel insets and a 6-pixel gutter between the two buttons.
        self.btn(c, x1 + 12, b1 + 90, half1, 26, "cap_src_mgr_open", "Sources & Overlays", 0);
        self.btn(c, x1 + 12 + half1 + 6, b1 + 90, iw1 - half1 - 6, 26, "cap_radio_open", "Radio & Podcasts", 0);

        let pb_label = self
            .pb_list
            .get(self.pb_idx)
            .map(|name| format!("Run: {name}"))
            .unwrap_or_else(|| "No playbooks".into());
        let b2 = c.dock_pane(
            x2,
            strip_y,
            gw,
            strip_h,
            "AI ASSISTANCE",
            if self.edit.extra.ai_assist { "ON" } else { "LOCAL ONLY" },
            if self.edit.extra.ai_assist { CYAN } else { SOFT },
        );
        let iw2 = gw - 24;
        self.toggle(c, x2 + 12, b2 + 2, iw2, "aifx", "Enable AI assistance", self.edit.extra.ai_assist);
        self.seg_row(
            c,
            x2 + 12,
            b2 + 35,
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
            b2 + 65,
            iw2,
            if self.edit.extra.ai_assist {
                [
                    "Resize without extra sharpening.",
                    "Learn a detail filter from the current film.",
                    "Uses your selected worker in Connections.",
                    "DVD Play / configured AI",
                ][mode]
            } else {
                "Everything runs locally when AI is off."
            },
            11,
            false,
            SOFT,
        );
        self.btn(c, x2 + 12, b2 + 88, 26, 26, "cap_pb_prev", "<", 0);
        self.btn(
            c,
            x2 + 42,
            b2 + 88,
            (iw2 - 146).max(40),
            26,
            "cap_pb_run",
            &pb_label,
            if self.pb_list.is_empty() { 3 } else { 2 },
        );
        self.btn(c, x2 + 12 + iw2 - 100, b2 + 88, 26, 26, "cap_pb_next", ">", 0);
        self.btn(c, x2 + 12 + iw2 - 70, b2 + 88, 70, 26, "cap_pb_open", "Playbooks", 0);

        let b3 = c.dock_pane(x3, strip_y, gw3, strip_h, "UPSCALING PIPELINE", "", SOFT);
        let iw3 = gw3 - 24;
        self.seg_row(
            c,
            x3 + 12,
            b3 + 4,
            (iw3 - 134).max(108),
            26,
            &[
                ("size0", "Source", self.edit.height == 0),
                ("size1080", "1080p", self.edit.height == 1080),
                ("size2160", "4K", self.edit.height == 2160),
            ],
        );
        self.btn(
            c,
            x3 + 12 + iw3 - 128,
            b3 + 4,
            128,
            26,
            "cap_hk_open",
            "Hotkeys & Macros",
            if !self.hk_profile.bindings.is_empty() || !self.hk_profile.macros.is_empty() {
                2
            } else {
                0
            },
        );
        self.toggle(c, x3 + 12, b3 + 35, iw3, "hw", "Use graphics hardware", self.edit.hw);
        c.txt(
            x3 + 12,
            b3 + 67,
            iw3,
            "Applies across capture, disc intake and render queue.",
            11,
            false,
            MUTED,
        );
        let macro_label = self
            .hk_profile
            .macros
            .get(self.hk_macro_idx)
            .map(|m| format!("Run macro: {}", m.name))
            .unwrap_or_else(|| "No macros".into());
        self.btn(c, x3 + 12, b3 + 88, 26, 26, "cap_macro_prev", "<", 0);
        self.btn(
            c,
            x3 + 42,
            b3 + 88,
            (iw3 - 60).max(40),
            26,
            "cap_macro_run",
            &macro_label,
            if self.hk_profile.macros.is_empty() { 3 } else { 2 },
        );
        self.btn(c, x3 + 12 + iw3 - 26, b3 + 88, 26, 26, "cap_macro_next", ">", 0);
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
            .filter(|t| **t == crate::capture_studio_widgets::TallyState::OnAir)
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
        let cmds = crate::capture_studio_widgets::PAD_KEY_COMMANDS;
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
        let pad_mode_full = if pad_mode == crate::capture_studio_widgets::ProductMode::Professional {
            "Professional Mode"
        } else {
            "Standard Mode"
        };
        let mode_w = 136;
        let mode_x = inner_x + inner_w - mode_w;
        self.btn(
            c,
            mode_x,
            body_y + 4,
            mode_w,
            24,
            "pad_mode",
            pad_mode_full,
            if pad_mode == crate::capture_studio_widgets::ProductMode::Professional { 2 } else { 0 },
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
                .unwrap_or(crate::capture_studio_widgets::TallyState::Off);
            let hot = self.hit(c, kx, ky, key_w, key_h, &format!("pad_key:{}", key.index));
            let selected = key.index == pad_selected_key;
            let bg = match tally {
                crate::capture_studio_widgets::TallyState::OnAir => 0x5c1f28,
                crate::capture_studio_widgets::TallyState::Preview => 0x523b1c,
                crate::capture_studio_widgets::TallyState::Off => FIELD,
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
        let pad_clip_note = self.macro_pad_clip_note();
        c.txt(inner_x + 260, clip_y + 5, (inner_x + inner_w - (inner_x + 260)).max(40), &pad_clip_note, 11, false, SOFT);
    }

    pub(crate) fn capture_studio_clip_note(&self) -> String {
        match self.capture_studio.last_clip() {
            Some(receipt) => receipt.studio_summary(),
            None => "no clip saved".to_owned(),
        }
    }

    pub(crate) fn macro_pad_clip_note(&self) -> String {
        match self.stream_deck.last_clip() {
            Some(receipt) => receipt.pad_summary(),
            None => "Replay ring ready".to_owned(),
        }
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
        let font_size = if h <= 20 { 11 } else { 13 };
        c.text(
            x + 10,
            y,
            w - 20,
            h,
            if value.is_empty() { placeholder } else { value },
            font_size,
            false,
            if value.is_empty() { MUTED } else { WHITE },
            0,
        );
        if active {
            self.record_text_caret(
                c,
                x,
                y,
                w,
                h,
                x + 10,
                y,
                (w - 20).max(20),
                h,
                value,
                font_size,
                false,
                false,
            );
        }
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
        let pb_decl = crate::catalog_widgets::capture_playbooks_widget();
        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(
            x,
            t + 18,
            span - 210,
            pb_decl.root_title("Capture Playbooks"),
            22,
            true,
            WHITE,
        );
        self.btn(c, right - 92, t + 16, 92, 32, "pb:close", "Close", 0);
        self.btn(c, right - 196, t + 16, 96, 32, "pb:refresh", "Refresh", 0);
        self.toggle(
            c,
            x,
            t + 54,
            span,
            "pb:auto_toggle",
            "Evaluate playbook triggers automatically on studio events",
            self.pb_auto,
        );
        let list_w = 240;
        let edit_x = x + list_w + 18;
        let edit_w = span - list_w - 18;
        let list = self.pb_list.clone();
        let list_top = t + 126;
        let list_avail = (bottom - 62 - list_top).max(34);
        let row_step = 34;
        let visible = (list_avail / row_step).max(1) as usize;
        let max_scroll = list.len().saturating_sub(visible);
        self.pb_scroll = self.pb_scroll.min(max_scroll);
        c.txt(
            x,
            t + 98,
            list_w - 68,
            &format!("Playbooks ({})", list.len()),
            14,
            true,
            CYAN,
        );
        if list.len() > visible {
            self.btn(
                c,
                x + list_w - 60,
                t + 94,
                28,
                26,
                if self.pb_scroll > 0 { "pb:scroll_prev" } else { "" },
                "<",
                0,
            );
            self.btn(
                c,
                x + list_w - 28,
                t + 94,
                28,
                26,
                if self.pb_scroll + visible < list.len() { "pb:scroll_next" } else { "" },
                ">",
                0,
            );
        }
        for (slot, (idx, name)) in list
            .iter()
            .enumerate()
            .skip(self.pb_scroll)
            .take(visible)
            .enumerate()
        {
            self.btn(
                c,
                x,
                list_top + slot as i32 * row_step,
                list_w,
                28,
                &format!("pb:select:{idx}"),
                name,
                if idx == self.pb_idx { 2 } else { 0 },
            );
        }
        if list.is_empty() {
            c.txt(x, list_top + 4, list_w, "No saved playbooks yet.", 13, false, MUTED);
        }
        self.btn(c, x, bottom - 52, 116, 32, "pb:new", "New playbook", 0);
        self.btn(
            c,
            x + 124,
            bottom - 52,
            116,
            32,
            "pb:run",
            "Run selected",
            if list.is_empty() { 3 } else { 1 },
        );

        // Right column: lossless editor preserving title, variables, base actions, and all triggers/actions.
        let stem_w = 210;
        let title_x = edit_x + stem_w + 14;
        let title_w = (edit_w - stem_w - 14).max(120);
        c.txt(edit_x, t + 96, stem_w, "File stem", 12, true, WHITE);
        let pb_name = self.pb_name.clone();
        self.studio_field(
            c,
            edit_x,
            t + 114,
            stem_w,
            28,
            "pb:edit:name",
            self.pb_editing == "name",
            &pb_name,
            "studio-rule",
        );
        c.txt(title_x, t + 96, title_w, "Playbook heading title", 12, true, WHITE);
        let pb_title = self.pb_title.clone();
        self.studio_field(
            c,
            title_x,
            t + 114,
            title_w,
            28,
            "pb:edit:title",
            self.pb_editing == "title",
            &pb_title,
            "Defaults to file stem",
        );

        c.txt(
            edit_x,
            t + 150,
            edit_w,
            "Base actions (unconditional; separate multiple commands with ;)",
            12,
            true,
            WHITE,
        );
        let pb_base = self.pb_base_actions_buf.clone();
        self.studio_field(
            c,
            edit_x,
            t + 168,
            edit_w,
            28,
            "pb:edit:base_actions",
            self.pb_editing == "base_actions",
            &pb_base,
            "Optional unconditional studio actions",
        );

        let trig_total = self
            .pb_doc
            .as_ref()
            .map(|d| d.triggers.len())
            .unwrap_or(0)
            .max(1);
        let trig_disp = self.pb_trig_idx.min(trig_total - 1) + 1;
        c.txt(
            edit_x,
            t + 206,
            150,
            &format!("Trigger {trig_disp} of {trig_total}"),
            13,
            true,
            CYAN,
        );
        self.btn(c, edit_x + 156, t + 202, 28, 26, "pb:trig_prev", "<", 0);
        self.btn(c, edit_x + 188, t + 202, 28, 26, "pb:trig_next", ">", 0);
        self.btn(c, edit_x + 224, t + 202, 108, 26, "pb:trig_add", "Add trigger", 0);
        self.btn(c, edit_x + 338, t + 202, 104, 26, "pb:trig_del", "Remove trig", 0);

        c.txt(edit_x, t + 240, 104, "Trigger name", 12, true, WHITE);
        let pb_tname = self.pb_trig_name.clone();
        self.studio_field(
            c,
            edit_x + 110,
            t + 234,
            edit_w - 110,
            28,
            "pb:edit:trig_name",
            self.pb_editing == "trig_name",
            &pb_tname,
            "Defaults to file stem",
        );

        c.txt(edit_x, t + 270, edit_w, "Trigger condition (when)", 12, true, WHITE);
        let pb_when = self.pb_when.clone();
        self.studio_field(
            c,
            edit_x,
            t + 288,
            edit_w,
            28,
            "pb:edit:when",
            self.pb_editing == "when",
            &pb_when,
            "capture.running == true",
        );
        c.txt(
            edit_x,
            t + 324,
            edit_w,
            "Trigger actions (separate multiple commands with ;)",
            12,
            true,
            WHITE,
        );
        let pb_action = self.pb_action.clone();
        self.studio_field(
            c,
            edit_x,
            t + 342,
            edit_w,
            28,
            "pb:edit:action",
            self.pb_editing == "action",
            &pb_action,
            "audio_gain track=1 gain_db=\"-3\"",
        );
        let var_count = self
            .pb_doc
            .as_ref()
            .map(|d| d.variables.len())
            .unwrap_or(0);
        c.txt(
            edit_x,
            t + 378,
            edit_w,
            &format!(
                "{var_count} table variable(s) preserved · Runtime: scene, capture.running, encoder.codec, container, audio.level, video.mean_luma"
            ),
            11,
            false,
            SOFT,
        );
        self.btn(
            c,
            edit_x,
            t + 402,
            160,
            34,
            "pb:save",
            pb_decl.action_label("playbook_save", "Save playbook"),
            1,
        );
        let note = self.pb_note.clone();
        c.txt(edit_x, bottom - 46, edit_w, &note, 13, false, AMBER);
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
        let hk_decl = crate::catalog_widgets::hotkey_macros_widget();
        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(
            x,
            t + 16,
            span - 220,
            hk_decl.root_title("Hotkeys & Macros"),
            22,
            true,
            WHITE,
        );
        self.btn(c, right - 92, t + 14, 92, 32, "hk:close", "Close", 0);
        self.btn(c, right - 204, t + 14, 104, 32, "hk:load", "Load profile", 0);
        let half = (span - 16) / 2;
        self.toggle(c, x, t + 52, half, "hk:toggle_enabled", "Enable hotkeys", self.hk_enabled);
        self.toggle(
            c,
            x + half + 16,
            t + 52,
            half,
            "hk:toggle_rules",
            "Auto scene rules",
            self.hk_auto_rules,
        );
        let focus_label = match self.hk_focus_policy.as_str() {
            "focused" => "Focus: Window",
            "unfocused" => "Focus: Background",
            _ => "Focus: Always",
        };
        self.btn(
            c,
            x,
            t + 96,
            172,
            28,
            "hk:tab:bindings",
            &format!("Bindings ({})", self.hk_profile.bindings.len()),
            if self.hk_tab == 0 { 2 } else { 0 },
        );
        self.btn(
            c,
            x + 180,
            t + 96,
            164,
            28,
            "hk:tab:rules",
            &format!("Scene Rules ({})", self.hk_profile.rules.len()),
            if self.hk_tab == 1 { 2 } else { 0 },
        );
        self.btn(c, x + 352, t + 96, 170, 28, "hk:focus_cycle", focus_label, 0);

        if self.hk_tab == 0 {
            let op_names = [
                "Switch scene",
                "Toggle mute",
                "Flush replay",
                "Toggle record",
                "Toggle stream",
                "Run macro",
            ];
            let op_label = op_names[self.hk_op_idx % op_names.len()];
            c.txt(x, t + 132, half, "Key stroke", 12, true, WHITE);
            let stroke = self.hk_stroke.clone();
            self.studio_field(
                c,
                x,
                t + 148,
                half,
                28,
                "hk:edit:stroke",
                self.hk_editing == "stroke",
                &stroke,
                "control+shift+m",
            );
            c.txt(x + half + 16, t + 132, half, "Operation & target", 12, true, WHITE);
            self.btn(c, x + half + 16, t + 148, 150, 28, "hk:op_cycle", op_label, 2);
            let target = self.hk_target.clone();
            self.studio_field(
                c,
                x + half + 174,
                t + 148,
                half - 158,
                28,
                "hk:edit:target",
                self.hk_editing == "target",
                &target,
                "Scene or macro name",
            );
            self.btn(c, x, t + 186, 144, 28, "hk:add_binding", "Add binding", 1);
            let mname = self.hk_macro_name.clone();
            self.studio_field(
                c,
                x + 154,
                t + 186,
                180,
                28,
                "hk:edit:macro_name",
                self.hk_editing == "macro_name",
                &mname,
                "studio-macro",
            );
            let mdelay = self.hk_macro_delay.clone();
            self.studio_field(
                c,
                x + 342,
                t + 186,
                84,
                28,
                "hk:edit:delay",
                self.hk_editing == "delay",
                &mdelay,
                "0",
            );
            self.btn(c, x + 434, t + 186, 142, 28, "hk:add_macro_step", "Add macro step", 0);
            self.btn(c, x + 584, t + 186, 126, 28, "hk:run_macro", "Run macro", 2);

            let bindings = self.hk_profile.bindings.clone();
            let list_top = t + 244;
            let row_step = 34;
            let visible = ((bottom - 58 - list_top).max(row_step) / row_step).max(1) as usize;
            let max_scroll = bindings.len().saturating_sub(visible);
            self.hk_scroll = self.hk_scroll.min(max_scroll);
            if bindings.len() > visible {
                self.btn(
                    c,
                    right - 62,
                    t + 96,
                    28,
                    28,
                    if self.hk_scroll > 0 { "hk:scroll_prev" } else { "" },
                    "<",
                    0,
                );
                self.btn(
                    c,
                    right - 28,
                    t + 96,
                    28,
                    28,
                    if self.hk_scroll + visible < bindings.len() {
                        "hk:scroll_next"
                    } else {
                        ""
                    },
                    ">",
                    0,
                );
            }
            c.txt(
                x,
                t + 222,
                span,
                &format!(
                    "Bindings ({})   /   Macros ({})   /   Scene rules ({})",
                    bindings.len(),
                    self.hk_profile.macros.len(),
                    self.hk_profile.rules.len()
                ),
                12,
                true,
                CYAN,
            );
            if bindings.is_empty() {
                c.txt(
                    x,
                    list_top + 4,
                    span,
                    "No hotkey bindings configured yet.",
                    13,
                    false,
                    MUTED,
                );
            }
            for (slot, (idx, binding)) in bindings
                .iter()
                .enumerate()
                .skip(self.hk_scroll)
                .take(visible)
                .enumerate()
            {
                let y = list_top + slot as i32 * row_step;
                let formatted_op = Self::format_hotkey_operation(&binding.operation);
                c.txt(
                    x,
                    y + 5,
                    span - 110,
                    &format!("{}   ·   {formatted_op}", binding.stroke),
                    13,
                    false,
                    WHITE,
                );
                self.btn(
                    c,
                    right - 96,
                    y,
                    96,
                    28,
                    &format!("hk:del_binding:{idx}"),
                    "Remove",
                    0,
                );
            }
        } else {
            let kind_labels = [
                "Window title",
                "Window process",
                "Audio level (%)",
                "Idle at least (ms)",
                "Schedule (min)",
            ];
            let kind_hints = [
                "Substring (e.g. Slides)",
                "Process (e.g. player)",
                "Enter,Exit % (40,10)",
                "Idle ms (e.g. 5000)",
                "Start,End min (1320,360)",
            ];
            let kind_idx = self.hk_rule_kind_idx % kind_labels.len();
            c.txt(x, t + 132, 160, "Rule ID", 12, true, WHITE);
            let rid = self.hk_rule_id.clone();
            self.studio_field(
                c,
                x,
                t + 148,
                160,
                28,
                "hk:edit:rule_id",
                self.hk_editing == "rule_id",
                &rid,
                "rule-id",
            );
            c.txt(x + 170, t + 132, 170, "Target scene", 12, true, WHITE);
            let rscene = self.hk_rule_scene.clone();
            self.studio_field(
                c,
                x + 170,
                t + 148,
                170,
                28,
                "hk:edit:rule_scene",
                self.hk_editing == "rule_scene",
                &rscene,
                "Scene name",
            );
            c.txt(x + 350, t + 132, 168, "Trigger kind", 12, true, WHITE);
            self.btn(
                c,
                x + 350,
                t + 148,
                168,
                28,
                "hk:rule_kind_cycle",
                kind_labels[kind_idx],
                2,
            );
            c.txt(x + 528, t + 132, span - 528, "Condition value", 12, true, WHITE);
            let rparam = self.hk_rule_param.clone();
            self.studio_field(
                c,
                x + 528,
                t + 148,
                span - 528,
                28,
                "hk:edit:rule_param",
                self.hk_editing == "rule_param",
                &rparam,
                kind_hints[kind_idx],
            );

            c.txt(x, t + 182, 110, "Priority", 12, true, WHITE);
            let rprio = self.hk_rule_priority.clone();
            self.studio_field(
                c,
                x,
                t + 198,
                110,
                28,
                "hk:edit:rule_priority",
                self.hk_editing == "rule_priority",
                &rprio,
                "100",
            );
            c.txt(x + 122, t + 182, 120, "Hold ms", 12, true, WHITE);
            let rhold = self.hk_rule_hold.clone();
            self.studio_field(
                c,
                x + 122,
                t + 198,
                120,
                28,
                "hk:edit:rule_hold",
                self.hk_editing == "rule_hold",
                &rhold,
                "500",
            );
            c.txt(x + 254, t + 182, 120, "Release ms", 12, true, WHITE);
            let rrel = self.hk_rule_release.clone();
            self.studio_field(
                c,
                x + 254,
                t + 198,
                120,
                28,
                "hk:edit:rule_release",
                self.hk_editing == "rule_release",
                &rrel,
                "1000",
            );
            self.btn(c, x + 388, t + 198, 148, 28, "hk:save_rule", "Save scene rule", 1);

            let rules = self.hk_profile.rules.clone();
            let list_top = t + 254;
            let row_step = 34;
            let visible = ((bottom - 58 - list_top).max(row_step) / row_step).max(1) as usize;
            let max_scroll = rules.len().saturating_sub(visible);
            self.hk_rule_scroll = self.hk_rule_scroll.min(max_scroll);
            if rules.len() > visible {
                self.btn(
                    c,
                    right - 62,
                    t + 96,
                    28,
                    28,
                    if self.hk_rule_scroll > 0 { "hk:rule_prev" } else { "" },
                    "<",
                    0,
                );
                self.btn(
                    c,
                    right - 28,
                    t + 96,
                    28,
                    28,
                    if self.hk_rule_scroll + visible < rules.len() {
                        "hk:rule_next"
                    } else {
                        ""
                    },
                    ">",
                    0,
                );
            }
            c.txt(
                x,
                t + 232,
                span,
                "Scene-switch rules (select any row to load & edit)",
                12,
                true,
                CYAN,
            );
            if rules.is_empty() {
                c.txt(
                    x,
                    list_top + 4,
                    span,
                    "No automatic scene-switch rules configured yet.",
                    13,
                    false,
                    MUTED,
                );
            }
            for (slot, (idx, rule)) in rules
                .iter()
                .enumerate()
                .skip(self.hk_rule_scroll)
                .take(visible)
                .enumerate()
            {
                let y = list_top + slot as i32 * row_step;
                let summary = format!(
                    "{} (p={}) -> {} · {}",
                    rule.id,
                    rule.priority,
                    rule.scene,
                    Self::format_rule_trigger(&rule.trigger)
                );
                self.btn(
                    c,
                    x,
                    y,
                    span - 106,
                    28,
                    &format!("hk:select_rule:{idx}"),
                    &summary,
                    if self.hk_rule_id == rule.id { 2 } else { 0 },
                );
                self.btn(
                    c,
                    right - 96,
                    y,
                    96,
                    28,
                    &format!("hk:del_rule:{idx}"),
                    "Remove",
                    0,
                );
            }
        }
        self.btn(c, x, bottom - 50, 152, 34, "hk:save", "Save profile", 1);
        let note = self.hk_note.clone();
        c.txt(x + 168, bottom - 42, span - 168, &note, 13, false, AMBER);
    }

    /// The control-surface panel. The widget declaration names the panel and
    /// the buttons, so the window and the design agree on what the panel
    /// offers.
    fn draw_midi_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        self.hits.clear();
        for p in c.data() {
            *p = mix(*p, 0x050a12, 0.72);
        }
        let sw = (w - 48).min(880);
        let sh = (h - 48).min(660);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 24;
        let span = sw - 48;
        let right = x + span;
        let bottom = t + sh;
        let decl = crate::catalog_widgets::midi_control_widget();
        c.panel(l, t, sw, sh, 18, PANEL, 0x3c536a);
        c.txt(
            x,
            t + 16,
            span - 332,
            decl.root_title("MIDI Control"),
            22,
            true,
            WHITE,
        );
        let catalog_label = if self.midi_catalog_open {
            "Bindings".to_owned()
        } else {
            decl.action_label("midi_actions", "Catalog").to_owned()
        };
        self.btn(
            c,
            right - 316,
            t + 14,
            104,
            32,
            "midi:action:midi_actions",
            &catalog_label,
            if self.midi_catalog_open { 2 } else { 0 },
        );
        self.btn(c, right - 204, t + 14, 104, 32, "midi:reload", "Reload", 0);
        self.btn(c, right - 92, t + 14, 92, 32, "midi:close", "Close", 0);

        let half = (span - 16) / 2;
        let dev_y = t + 54;
        let input_selected = midi_port_label(&self.midi_inputs, &self.midi_input_device);
        let output_selected = midi_port_label(&self.midi_outputs, &self.midi_output_device);
        c.txt(
            x,
            dev_y,
            half,
            &format!("Input ports ({})", self.midi_inputs.len()),
            12,
            true,
            WHITE,
        );
        self.btn(c, x, dev_y + 16, 26, 26, "midi:input_prev", "<", 0);
        self.btn(
            c,
            x + 30,
            dev_y + 16,
            half - 60,
            26,
            "midi:input_next",
            &input_selected,
            0,
        );
        self.btn(c, x + half - 26, dev_y + 16, 26, 26, "midi:input_next", ">", 0);

        c.txt(
            x + half + 16,
            dev_y,
            half,
            &format!("Output ports ({})", self.midi_outputs.len()),
            12,
            true,
            WHITE,
        );
        self.btn(c, x + half + 16, dev_y + 16, 26, 26, "midi:output_prev", "<", 0);
        self.btn(
            c,
            x + half + 46,
            dev_y + 16,
            half - 60,
            26,
            "midi:output_next",
            &output_selected,
            0,
        );
        self.btn(
            c,
            x + half + 16 + half - 26,
            dev_y + 16,
            26,
            26,
            "midi:output_next",
            ">",
            0,
        );
        let ports_summary = midi_ports_summary(&self.midi_inputs, &self.midi_outputs);
        c.txt(x, dev_y + 46, span, &ports_summary, 11, false, MUTED);

        let field_y = t + 118;
        c.txt(
            x,
            field_y,
            half,
            &format!("Trigger ({} kinds)", self.midi_catalog_triggers.len()),
            12,
            true,
            WHITE,
        );
        let trigger = self.midi_trigger_buf.clone();
        self.btn(c, x, field_y + 16, 26, 28, "midi:trigger_prev", "<", 0);
        self.studio_field(
            c,
            x + 30,
            field_y + 16,
            half - 60,
            28,
            "midi:edit:trigger",
            self.midi_editing == "trigger",
            &trigger,
            "note:36",
        );
        self.btn(
            c,
            x + half - 26,
            field_y + 16,
            26,
            28,
            "midi:trigger_next",
            ">",
            0,
        );
        c.txt(
            x + half + 16,
            field_y,
            half,
            &format!("Target action ({} catalog)", self.midi_catalog_actions.len()),
            12,
            true,
            WHITE,
        );
        let target = self.midi_target_buf.clone();
        self.btn(
            c,
            x + half + 16,
            field_y + 16,
            26,
            28,
            "midi:catalog_action_prev",
            "<",
            0,
        );
        self.studio_field(
            c,
            x + half + 46,
            field_y + 16,
            half - 60,
            28,
            "midi:edit:target",
            self.midi_editing == "target",
            &target,
            "toggle_recording",
        );
        self.btn(
            c,
            x + half + 16 + half - 26,
            field_y + 16,
            26,
            28,
            "midi:catalog_action_next",
            ">",
            0,
        );

        let button_y = t + 172;
        let mut bx = x;
        for (command, fallback, kind) in [
            ("midi_bind", "Bind", 1),
            ("midi_learn", "Learn", 2),
            ("midi_unbind", "Unbind", 0),
            ("midi_profile_save", "Save profile", 0),
            ("midi_profile_activate", "Activate profile", 0),
        ] {
            let label = decl.action_label(command, fallback).to_owned();
            self.btn(c, bx, button_y, 126, 30, &format!("midi:action:{command}"), &label, kind);
            bx += 134;
        }
        if self.midi_learning.is_some() || self.midi_listener.is_some() {
            self.btn(c, bx, button_y, 118, 30, "midi:learn_cancel", "Cancel learn", 0);
        }
        let feedback_label = if self.midi_feedback {
            "Feedback on"
        } else {
            "Feedback off"
        };
        self.toggle(
            c,
            x,
            button_y + 38,
            176,
            "midi:action:midi_feedback_toggle",
            feedback_label,
            self.midi_feedback,
        );
        let timing_y = button_y + 40;
        c.txt(x + 188, timing_y + 5, 68, "Learn ms", 12, true, WHITE);
        let learn_buf = self.midi_learn_timeout_buf.clone();
        self.btn(c, x + 258, timing_y, 26, 26, "midi:learn_timeout_dec", "-", 0);
        self.studio_field(
            c,
            x + 288,
            timing_y,
            88,
            26,
            "midi:edit:learn_timeout",
            self.midi_editing == "learn_timeout",
            &learn_buf,
            "30000",
        );
        self.btn(c, x + 380, timing_y, 26, 26, "midi:learn_timeout_inc", "+", 0);
        c.txt(x + 420, timing_y + 5, 60, "Hold ms", 12, true, WHITE);
        let hold_buf = self.midi_note_hold_buf.clone();
        self.btn(c, x + 482, timing_y, 26, 26, "midi:note_hold_dec", "-", 0);
        self.studio_field(
            c,
            x + 512,
            timing_y,
            78,
            26,
            "midi:edit:note_hold",
            self.midi_editing == "note_hold",
            &hold_buf,
            "120",
        );
        self.btn(c, x + 594, timing_y, 26, 26, "midi:note_hold_inc", "+", 0);
        self.btn(c, x + 632, timing_y, 80, 26, "midi:timings_apply", "Apply", 0);

        let profile_y = t + 246;
        c.txt(x, profile_y, 96, "Profile", 12, true, WHITE);
        let profile_name = self
            .midi_profiles
            .get(self.midi_profile_idx)
            .cloned()
            .unwrap_or_else(|| self.midi_active.clone());
        let profile_label = if profile_name.is_empty() {
            "No profile".to_owned()
        } else {
            profile_name.clone()
        };
        self.btn(c, x + 96, profile_y - 6, 26, 26, "midi:profile_prev", "<", 0);
        self.btn(c, x + 128, profile_y - 6, 190, 26, "midi:profile_field", &profile_label, 0);
        self.btn(c, x + 324, profile_y - 6, 26, 26, "midi:profile_next", ">", 0);
        let profile_buf = self.midi_profile_buf.clone();
        self.studio_field(
            c,
            x + 358,
            profile_y - 6,
            (span - 428).max(160),
            26,
            "midi:edit:profile",
            self.midi_editing == "profile",
            &profile_buf,
            "Profile name",
        );

        let list_top = t + 288;
        let row_step = 30;
        let visible = ((bottom - 56 - list_top).max(row_step) / row_step).max(1) as usize;
        if self.midi_catalog_open {
            let mut rows: Vec<(String, String, String)> = Vec::with_capacity(
                self.midi_catalog_actions.len() + self.midi_catalog_triggers.len(),
            );
            for (idx, (kind, detail)) in self.midi_catalog_actions.iter().enumerate() {
                rows.push((
                    format!("midi:pick_action:{idx}"),
                    format!("action: {kind}"),
                    detail.clone(),
                ));
            }
            for (idx, (template, detail)) in self.midi_catalog_triggers.iter().enumerate() {
                rows.push((
                    format!("midi:pick_trigger:{idx}"),
                    format!("trigger: {template}"),
                    detail.clone(),
                ));
            }
            let max_scroll = rows.len().saturating_sub(visible);
            self.midi_catalog_scroll = self.midi_catalog_scroll.min(max_scroll);
            if rows.len() > visible {
                self.btn(
                    c,
                    right - 62,
                    profile_y - 6,
                    28,
                    26,
                    if self.midi_catalog_scroll > 0 {
                        "midi:catalog_scroll_prev"
                    } else {
                        ""
                    },
                    "<",
                    0,
                );
                self.btn(
                    c,
                    right - 28,
                    profile_y - 6,
                    28,
                    26,
                    if self.midi_catalog_scroll + visible < rows.len() {
                        "midi:catalog_scroll_next"
                    } else {
                        ""
                    },
                    ">",
                    0,
                );
            }
            c.txt(
                x,
                list_top - 20,
                span,
                &format!(
                    "Catalog ({} actions   /   {} trigger kinds) — click a row to populate",
                    self.midi_catalog_actions.len(),
                    self.midi_catalog_triggers.len(),
                ),
                12,
                true,
                CYAN,
            );
            for (row, (hit_action, left_label, detail)) in rows
                .iter()
                .skip(self.midi_catalog_scroll)
                .take(visible)
                .enumerate()
            {
                let y = list_top + row as i32 * row_step;
                c.panel(x, y, span, row_step - 4, 8, FIELD, 0x22354a);
                let _ = self.hit(c, x, y, span, row_step - 4, hit_action);
                c.txt(x + 10, y + 4, 240, left_label, 13, true, CYAN);
                c.txt(x + 260, y + 4, span - 270, detail, 13, false, WHITE);
            }
        } else {
            let bindings = self.midi_bindings.clone();
            let max_scroll = bindings.len().saturating_sub(visible);
            self.midi_scroll = self.midi_scroll.min(max_scroll);
            if bindings.len() > visible {
                self.btn(
                    c,
                    right - 62,
                    profile_y - 6,
                    28,
                    26,
                    if self.midi_scroll > 0 {
                        "midi:scroll_prev"
                    } else {
                        ""
                    },
                    "<",
                    0,
                );
                self.btn(
                    c,
                    right - 28,
                    profile_y - 6,
                    28,
                    26,
                    if self.midi_scroll + visible < bindings.len() {
                        "midi:scroll_next"
                    } else {
                        ""
                    },
                    ">",
                    0,
                );
            }
            let learn_suffix = match (&self.midi_learning, self.midi_listener.is_some()) {
                (Some(target), true) => format!("   /   Listening ({target})"),
                (Some(target), false) => format!("   /   Learn armed ({target})"),
                (None, _) => String::new(),
            };
            c.txt(
                x,
                list_top - 20,
                span,
                &format!(
                    "Bindings ({})   /   Profiles ({})   /   Active: {}{}",
                    bindings.len(),
                    self.midi_profiles.len(),
                    if self.midi_active.is_empty() {
                        "none"
                    } else {
                        &self.midi_active
                    },
                    learn_suffix,
                ),
                12,
                true,
                CYAN,
            );
            if bindings.is_empty() {
                c.txt(
                    x,
                    list_top + 6,
                    span,
                    "No bindings yet. Bind a trigger to a target action.",
                    13,
                    false,
                    MUTED,
                );
            } else {
                for (row, (trigger, action)) in bindings
                    .iter()
                    .skip(self.midi_scroll)
                    .take(visible)
                    .enumerate()
                {
                    let y = list_top + row as i32 * row_step;
                    c.panel(x, y, span, row_step - 4, 8, FIELD, 0x22354a);
                    c.txt(x + 10, y + 4, 240, trigger, 13, true, CYAN);
                    c.txt(x + 260, y + 4, span - 270, action, 13, false, WHITE);
                }
            }
        }
        let note = self.midi_note.clone();
        c.txt(x, bottom - 40, span, &note, 13, false, AMBER);
    }

    fn format_hotkey_operation(op: &crate::hotkey_macros::Operation) -> String {
        use crate::hotkey_macros::Operation;
        match op {
            Operation::SwitchScene { scene } => format!("Switch scene: {scene}"),
            Operation::ToggleSourceMute => "Toggle source mute".to_owned(),
            Operation::FlushReplayBuffer => "Save replay buffer".to_owned(),
            Operation::ToggleRecording => "Toggle recording".to_owned(),
            Operation::ToggleStreaming => "Toggle streaming".to_owned(),
            Operation::AddChapterMarker { label } if label.is_empty() => {
                "Add chapter marker".to_owned()
            }
            Operation::AddChapterMarker { label } => format!("Add chapter marker: {label}"),
            Operation::SplitRecording => "Split recording".to_owned(),
            Operation::RunMacro { name } => format!("Run macro: {name}"),
        }
    }

    fn format_rule_trigger(trigger: &crate::hotkey_macros::RuleTrigger) -> String {
        use crate::hotkey_macros::RuleTrigger;
        match trigger {
            RuleTrigger::WindowTitle { contains } => format!("Title contains '{contains}'"),
            RuleTrigger::WindowProcess { process } => format!("Process '{process}'"),
            RuleTrigger::AudioLevel { enter_at, exit_at } => format!(
                "Audio enter {}% / exit {}%",
                (enter_at * 100.0).round() as i64,
                (exit_at * 100.0).round() as i64
            ),
            RuleTrigger::IdleAtLeast { millis } => format!("Idle >= {millis} ms"),
            RuleTrigger::ScheduledWindow { start, end } => {
                format!("Schedule {start}..{end} min")
            }
        }
    }

    fn format_playbook_action_line(act: &crate::capture_playbooks::Action) -> String {
        if act.arguments.is_empty() {
            return act.command.clone();
        }
        let args = act
            .arguments
            .iter()
            .map(|(k, v)| {
                if v.is_empty()
                    || v.chars().any(|c| {
                        c.is_whitespace() || matches!(c, '"' | '\'' | ';' | '-' | '{' | '}')
                    })
                {
                    format!("{k}=\"{v}\"")
                } else {
                    format!("{k}={v}")
                }
            })
            .collect::<Vec<_>>()
            .join(" ");
        format!("{} {args}", act.command)
    }

    fn format_playbook_actions_list(actions: &[crate::capture_playbooks::Action]) -> String {
        actions
            .iter()
            .map(Self::format_playbook_action_line)
            .collect::<Vec<_>>()
            .join(" ; ")
    }

    fn split_playbook_action_commands(raw: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut current = String::new();
        let mut quote: Option<char> = None;
        for ch in raw.chars() {
            match quote {
                Some(q) => {
                    if ch == q {
                        quote = None;
                    }
                    current.push(ch);
                }
                None => {
                    if ch == '"' || ch == '\'' {
                        quote = Some(ch);
                        current.push(ch);
                    } else if ch == ';' || ch == '\n' {
                        let trimmed = current.trim();
                        if !trimmed.is_empty() {
                            out.push(trimmed.to_owned());
                        }
                        current.clear();
                    } else {
                        current.push(ch);
                    }
                }
            }
        }
        let trimmed = current.trim();
        if !trimmed.is_empty() {
            out.push(trimmed.to_owned());
        }
        out
    }

    fn parse_playbook_actions_buf(raw: &str) -> R<Vec<crate::capture_playbooks::Action>> {
        let lines = Self::split_playbook_action_commands(raw);
        if lines.is_empty() {
            return Ok(Vec::new());
        }
        let snippet = format!("# Scratch\n\n```action\n{}\n```\n", lines.join("\n"));
        let parsed = crate::capture_playbooks::Playbook::parse(&snippet)
            .map_err(|e| e.to_string())?;
        Ok(parsed.base_actions)
    }

    fn load_trigger_fields_from_doc(&mut self) {
        if let Some(ref doc) = self.pb_doc {
            if !doc.triggers.is_empty() {
                self.pb_trig_idx = self.pb_trig_idx.min(doc.triggers.len() - 1);
                let trig = &doc.triggers[self.pb_trig_idx];
                self.pb_trig_name = trig.name.clone().unwrap_or_default();
                self.pb_when = trig.when.source().to_owned();
                self.pb_action = Self::format_playbook_actions_list(&trig.actions);
            } else {
                self.pb_trig_idx = 0;
                self.pb_trig_name.clear();
                self.pb_when.clear();
                self.pb_action.clear();
            }
        }
    }

    fn commit_current_trigger_into_doc(&mut self) -> R<()> {
        let when = self.pb_when.trim().to_owned();
        let act_raw = self.pb_action.trim().to_owned();
        let trig_name = {
            let t = self.pb_trig_name.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_owned())
            }
        };
        let doc = self.pb_doc.get_or_insert_with(|| crate::capture_playbooks::Playbook {
            name: if self.pb_title.trim().is_empty() {
                self.pb_name.trim().to_owned()
            } else {
                self.pb_title.trim().to_owned()
            },
            variables: crate::capture_playbooks::VariableTable::new(),
            base_actions: Vec::new(),
            triggers: Vec::new(),
        });
        if when.is_empty() && act_raw.is_empty() {
            if self.pb_trig_idx < doc.triggers.len() && doc.triggers.len() == 1 {
                doc.triggers.clear();
                self.pb_trig_idx = 0;
            }
            return Ok(());
        }
        if when.is_empty() && !act_raw.is_empty() && doc.triggers.is_empty() {
            // Unconditional actions with no trigger condition belong to base_actions.
            let extra = Self::parse_playbook_actions_buf(&act_raw)?;
            let mut base = Self::parse_playbook_actions_buf(&self.pb_base_actions_buf)?;
            base.extend(extra);
            self.pb_base_actions_buf = Self::format_playbook_actions_list(&base);
            self.pb_action.clear();
            return Ok(());
        }
        if when.is_empty() {
            return Err("Enter a trigger condition (when) or move unconditional steps to Base actions.".into());
        }
        let expr = crate::capture_playbooks::Expression::parse(&when)
            .map_err(|e| format!("Trigger condition: {}", e.message))?;
        expr.validate_condition()?;
        let actions = Self::parse_playbook_actions_buf(&act_raw)?;
        if actions.is_empty() {
            return Err("A trigger requires at least one studio action command.".into());
        }
        let updated = crate::capture_playbooks::Trigger {
            line: 1,
            name: trig_name.or_else(|| {
                let stem = self.pb_name.trim().trim_end_matches(".md");
                (!stem.is_empty()).then(|| stem.to_owned())
            }),
            when: expr,
            actions,
        };
        if self.pb_trig_idx < doc.triggers.len() {
            doc.triggers[self.pb_trig_idx] = updated;
        } else {
            doc.triggers.push(updated);
            self.pb_trig_idx = doc.triggers.len() - 1;
        }
        Ok(())
    }

    fn serialize_playbook_markdown(pb: &crate::capture_playbooks::Playbook) -> String {
        let mut out = format!("# {}\n\n", pb.name.trim());
        if !pb.variables.is_empty() {
            out.push_str("| Variable | Value |\n| --- | --- |\n");
            for name in pb.variables.names() {
                if let Some(val) = pb.variables.get(name) {
                    out.push_str(&format!("| {name} | {} |\n", val.display()));
                }
            }
            out.push('\n');
        }
        if !pb.base_actions.is_empty() {
            out.push_str("```action\n");
            for act in &pb.base_actions {
                out.push_str(&Self::format_playbook_action_line(act));
                out.push('\n');
            }
            out.push_str("```\n\n");
        }
        for trig in &pb.triggers {
            out.push_str("```trigger\n");
            if let Some(ref name) = trig.name {
                if !name.trim().is_empty() {
                    out.push_str(&format!("name: {}\n", name.trim()));
                }
            }
            out.push_str(&format!("when: {}\n", trig.when.source()));
            out.push_str("```\n\n");
            if !trig.actions.is_empty() {
                out.push_str("```action\n");
                for act in &trig.actions {
                    out.push_str(&Self::format_playbook_action_line(act));
                    out.push('\n');
                }
                out.push_str("```\n\n");
            }
        }
        out
    }

    fn load_playbook_into_editor(&mut self, idx: usize) {
        let Some(stem) = self.pb_list.get(idx).cloned() else {
            return;
        };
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
                self.pb_title = pb.name.clone();
                self.pb_base_actions_buf = Self::format_playbook_actions_list(&pb.base_actions);
                self.pb_trig_idx = 0;
                self.pb_doc = Some(pb);
                self.load_trigger_fields_from_doc();
            }
        }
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
            "scroll_prev" => {
                self.pb_scroll = self.pb_scroll.saturating_sub(1);
            }
            "scroll_next" => {
                if self.pb_scroll + 1 < self.pb_list.len() {
                    self.pb_scroll += 1;
                }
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
                self.pb_doc = None;
                self.pb_name = "new-playbook".into();
                self.pb_title.clear();
                self.pb_base_actions_buf.clear();
                self.pb_trig_idx = 0;
                self.pb_trig_name.clear();
                self.pb_when = "capture.running == true".into();
                self.pb_action = "audio_gain track=1 gain_db=\"-3\"".into();
                self.pb_editing = "name".into();
                self.all = true;
                self.pb_note = "Edit fields and press Save playbook.".into();
            }
            "trig_prev" => {
                let count = self.pb_doc.as_ref().map_or(0, |d| d.triggers.len());
                if count > 1 {
                    self.commit_current_trigger_into_doc()?;
                    self.pb_trig_idx = self.pb_trig_idx.checked_sub(1).unwrap_or(count - 1);
                    self.load_trigger_fields_from_doc();
                }
            }
            "trig_next" => {
                let count = self.pb_doc.as_ref().map_or(0, |d| d.triggers.len());
                if count > 1 {
                    self.commit_current_trigger_into_doc()?;
                    self.pb_trig_idx = (self.pb_trig_idx + 1) % count;
                    self.load_trigger_fields_from_doc();
                }
            }
            "trig_add" => {
                self.commit_current_trigger_into_doc()?;
                let doc = self.pb_doc.get_or_insert_with(|| crate::capture_playbooks::Playbook {
                    name: if self.pb_title.trim().is_empty() {
                        self.pb_name.trim().to_owned()
                    } else {
                        self.pb_title.trim().to_owned()
                    },
                    variables: crate::capture_playbooks::VariableTable::new(),
                    base_actions: Vec::new(),
                    triggers: Vec::new(),
                });
                let next_num = doc.triggers.len() + 1;
                let expr = crate::capture_playbooks::Expression::parse("capture.running == true")
                    .map_err(|e| e.to_string())?;
                let actions = Self::parse_playbook_actions_buf("audio_mute track=1 mute=true")?;
                doc.triggers.push(crate::capture_playbooks::Trigger {
                    line: 1,
                    name: Some(format!("trigger-{next_num}")),
                    when: expr,
                    actions,
                });
                self.pb_trig_idx = doc.triggers.len() - 1;
                self.load_trigger_fields_from_doc();
                self.pb_note = format!("Added trigger #{next_num}.");
            }
            "trig_del" => {
                if let Some(ref mut doc) = self.pb_doc {
                    if self.pb_trig_idx < doc.triggers.len() {
                        doc.triggers.remove(self.pb_trig_idx);
                        if self.pb_trig_idx >= doc.triggers.len() {
                            self.pb_trig_idx = doc.triggers.len().saturating_sub(1);
                        }
                    }
                }
                self.load_trigger_fields_from_doc();
                self.pb_note = "Removed trigger.".into();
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
                let base_actions = Self::parse_playbook_actions_buf(&self.pb_base_actions_buf)?;
                self.commit_current_trigger_into_doc()?;
                let pb = self.pb_doc.get_or_insert_with(|| crate::capture_playbooks::Playbook {
                    name: stem.clone(),
                    variables: crate::capture_playbooks::VariableTable::new(),
                    base_actions: Vec::new(),
                    triggers: Vec::new(),
                });
                pb.name = if self.pb_title.trim().is_empty() {
                    stem.clone()
                } else {
                    self.pb_title.trim().to_owned()
                };
                pb.base_actions = base_actions;
                let doc = Self::serialize_playbook_markdown(pb);
                let parsed =
                    crate::capture_playbooks::Playbook::parse(&doc).map_err(|e| e.to_string())?;
                self.pb_doc = Some(parsed);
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
                    self.load_playbook_into_editor(idx);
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

    fn build_gui_scene_rule(&self) -> R<crate::hotkey_macros::SceneRule> {
        use crate::hotkey_macros::{RuleTrigger, SceneRule};
        let id = self.hk_rule_id.trim().to_owned();
        if id.is_empty() {
            return Err("Enter a scene rule ID.".into());
        }
        let scene = self.hk_rule_scene.trim().to_owned();
        if scene.is_empty() {
            return Err("Enter a target scene name for the rule.".into());
        }
        let priority = self
            .hk_rule_priority
            .trim()
            .parse::<i64>()
            .map_err(|_| "Rule priority must be an integer.")?;
        let hold_ms = self
            .hk_rule_hold
            .trim()
            .parse::<u64>()
            .map_err(|_| "Rule hold duration must be a non-negative integer in ms.")?;
        let release_ms = self
            .hk_rule_release
            .trim()
            .parse::<u64>()
            .map_err(|_| "Rule release duration must be a non-negative integer in ms.")?;
        let param = self.hk_rule_param.trim();
        let trigger = match self.hk_rule_kind_idx % 5 {
            0 => {
                if param.is_empty() {
                    return Err("Enter a window title substring to match.".into());
                }
                RuleTrigger::WindowTitle {
                    contains: param.to_owned(),
                }
            }
            1 => {
                if param.is_empty() {
                    return Err("Enter a window process name to match.".into());
                }
                RuleTrigger::WindowProcess {
                    process: param.to_owned(),
                }
            }
            2 => {
                let (a, b) = param
                    .split_once(',')
                    .ok_or("Enter audio thresholds as ENTER,EXIT (e.g. 40,10).")?;
                let raw_enter = a
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| "Invalid audio enter threshold.")?;
                let raw_exit = b
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| "Invalid audio exit threshold.")?;
                let scale = if raw_enter > 1.0 || raw_exit > 1.0 {
                    0.01
                } else {
                    1.0
                };
                RuleTrigger::AudioLevel {
                    enter_at: (raw_enter * scale).clamp(0.0, 1.0),
                    exit_at: (raw_exit * scale).clamp(0.0, 1.0),
                }
            }
            3 => {
                let millis = param
                    .parse::<u64>()
                    .map_err(|_| "Idle threshold must be a non-negative integer in ms.")?;
                RuleTrigger::IdleAtLeast { millis }
            }
            _ => {
                let (a, b) = param
                    .split_once(',')
                    .ok_or("Enter schedule window as START_MIN,END_MIN (0..1439).")?;
                let start = a
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| "Invalid schedule start minute.")?;
                let end = b
                    .trim()
                    .parse::<u32>()
                    .map_err(|_| "Invalid schedule end minute.")?;
                RuleTrigger::ScheduledWindow { start, end }
            }
        };
        Ok(SceneRule {
            id,
            priority,
            scene,
            trigger,
            hold_ms,
            release_ms,
        })
    }

    fn hotkey_action(&mut self, action: &str) -> R<()> {
        use crate::hotkey_macros::{Binding, KeyStroke, Macro, MacroStep, RuleTrigger};
        match action {
            "close" => {
                self.hk_open = false;
                self.hk_editing.clear();
            }
            "tab:bindings" => {
                self.hk_tab = 0;
                self.hk_editing.clear();
            }
            "tab:rules" => {
                self.hk_tab = 1;
                self.hk_editing.clear();
            }
            "scroll_prev" => {
                self.hk_scroll = self.hk_scroll.saturating_sub(1);
            }
            "scroll_next" => {
                if self.hk_scroll + 1 < self.hk_profile.bindings.len() {
                    self.hk_scroll += 1;
                }
            }
            "rule_prev" => {
                self.hk_rule_scroll = self.hk_rule_scroll.saturating_sub(1);
            }
            "rule_next" => {
                if self.hk_rule_scroll + 1 < self.hk_profile.rules.len() {
                    self.hk_rule_scroll += 1;
                }
            }
            "focus_cycle" => {
                self.hk_focus_policy = match self.hk_focus_policy.as_str() {
                    "always" => "focused".into(),
                    "focused" => "unfocused".into(),
                    _ => "always".into(),
                };
                let _ = crate::engine_cli::settings_command(&[
                    "--settings-set".to_owned(),
                    format!("hotkeys.focus_policy={}", self.hk_focus_policy),
                ])?;
                self.sync_platform_hotkeys();
                self.hk_note = format!("Hotkey focus policy set to {}.", self.hk_focus_policy);
            }
            "toggle_enabled" => {
                self.hk_enabled = !self.hk_enabled;
                let _ = crate::engine_cli::settings_command(&[
                    "--settings-set".to_owned(),
                    format!("hotkeys.enabled={}", self.hk_enabled),
                ])?;
                self.sync_platform_hotkeys();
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
            "rule_kind_cycle" => {
                self.hk_rule_kind_idx = (self.hk_rule_kind_idx + 1) % 5;
                self.hk_rule_param = match self.hk_rule_kind_idx {
                    0 => "VLC".into(),
                    1 => "media_player".into(),
                    2 => "40,10".into(),
                    3 => "5000".into(),
                    _ => "1320,360".into(),
                };
            }
            "save_rule" => {
                let rule = self.build_gui_scene_rule()?;
                let rule_id = rule.id.clone();
                let mut draft = self.hk_profile.clone();
                if let Some(existing) = draft.rules.iter_mut().find(|r| r.id == rule_id) {
                    *existing = rule;
                } else {
                    draft.rules.push(rule);
                }
                draft.validate()?;
                self.hk_profile = draft;
                let _ = self.mcp.load_studio_hotkey_profile(&serde_json::json!({
                    "profile": self.hk_profile.to_json(),
                    "persist": false,
                }));
                self.hk_note = format!("Saved scene-switch rule {rule_id}.");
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
                self.sync_platform_hotkeys();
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
                let _ = self.mcp.load_studio_hotkey_profile(&serde_json::json!({
                    "profile": self.hk_profile.to_json(),
                    "persist": false,
                }))?;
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
                self.sync_platform_hotkeys();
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
                self.sync_platform_hotkeys();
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
                    self.sync_platform_hotkeys();
                    self.hk_note = format!("Removed binding {}.", removed.stroke);
                }
            }
            _ if action.starts_with("select_rule:") => {
                let idx = action["select_rule:".len()..].parse::<usize>().unwrap_or(usize::MAX);
                if let Some(rule) = self.hk_profile.rules.get(idx) {
                    self.hk_rule_id = rule.id.clone();
                    self.hk_rule_scene = rule.scene.clone();
                    self.hk_rule_priority = rule.priority.to_string();
                    self.hk_rule_hold = rule.hold_ms.to_string();
                    self.hk_rule_release = rule.release_ms.to_string();
                    match &rule.trigger {
                        RuleTrigger::WindowTitle { contains } => {
                            self.hk_rule_kind_idx = 0;
                            self.hk_rule_param = contains.clone();
                        }
                        RuleTrigger::WindowProcess { process } => {
                            self.hk_rule_kind_idx = 1;
                            self.hk_rule_param = process.clone();
                        }
                        RuleTrigger::AudioLevel { enter_at, exit_at } => {
                            self.hk_rule_kind_idx = 2;
                            self.hk_rule_param = format!("{},{}", enter_at, exit_at);
                        }
                        RuleTrigger::IdleAtLeast { millis } => {
                            self.hk_rule_kind_idx = 3;
                            self.hk_rule_param = millis.to_string();
                        }
                        RuleTrigger::ScheduledWindow { start, end } => {
                            self.hk_rule_kind_idx = 4;
                            self.hk_rule_param = format!("{start},{end}");
                        }
                    }
                    self.hk_note = format!("Editing scene rule {}.", rule.id);
                }
            }
            _ if action.starts_with("del_rule:") => {
                let idx = action["del_rule:".len()..].parse::<usize>().unwrap_or(usize::MAX);
                if idx < self.hk_profile.rules.len() {
                    let removed = self.hk_profile.rules.remove(idx);
                    let _ = self.mcp.load_studio_hotkey_profile(&serde_json::json!({
                        "profile": self.hk_profile.to_json(),
                        "persist": false,
                    }));
                    self.hk_note = format!("Removed scene rule {}.", removed.id);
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

    /// The profile the panel works on: the name the user typed, else the
    /// profile the list selects, else the profile that is active.
    fn midi_profile_name(&self) -> String {
        let typed = self.midi_profile_buf.trim();
        if !typed.is_empty() {
            return typed.to_owned();
        }
        if let Some(name) = self.midi_profiles.get(self.midi_profile_idx) {
            return name.clone();
        }
        self.midi_active.clone()
    }

    /// Runs one control-surface operation and reads the answer back into
    /// the panel.
    fn run_midi(&mut self, request: serde_json::Value, done: &str) -> R<()> {
        match self.mcp.run_midi_control(&request) {
            Ok(_) => {
                self.refresh_midi_state();
                self.midi_note = done.to_owned();
                Ok(())
            }
            Err(error) => {
                self.midi_note = error.clone();
                Err(error)
            }
        }
    }

    /// Parses and persists the runtime MIDI learn timeout in milliseconds.
    fn resolve_midi_learn_timeout_ms(&mut self) -> R<u64> {
        let raw = self.midi_learn_timeout_buf.trim();
        let ms = if raw.is_empty() {
            crate::engine_cli::runtime_settings()
                .ok()
                .and_then(|s| s.get_int("midi.learn_timeout_ms").ok())
                .and_then(|v| u64::try_from(v).ok())
                .filter(|v| *v > 0)
                .unwrap_or(disc_library::midi_control::DEFAULT_LEARN_TIMEOUT_MS)
        } else {
            let parsed = raw
                .parse::<u64>()
                .map_err(|_| "MIDI learn timeout must be a positive integer in milliseconds.".to_owned())?;
            if parsed == 0 {
                return Err("MIDI learn timeout must be greater than zero milliseconds.".into());
            }
            parsed
        };
        if ms != self.midi_learn_timeout_ms {
            let _ = crate::engine_cli::settings_command(&[
                "--settings-set".to_owned(),
                format!("midi.learn_timeout_ms={ms}"),
            ])?;
        }
        self.midi_learn_timeout_ms = ms;
        self.midi_learn_timeout_buf = ms.to_string();
        Ok(ms)
    }

    /// Parses and persists the runtime MIDI note echo hold duration in milliseconds.
    fn apply_midi_note_hold_ms(&mut self, ms: u64) -> R<()> {
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("midi.note_hold_ms={ms}"),
        ])?;
        self.midi_note_hold_ms = ms;
        self.midi_note_hold_buf = ms.to_string();
        self.run_midi(
            serde_json::json!({ "action": "feedback", "note_hold_ms": ms }),
            &format!("MIDI note hold set to {ms} ms."),
        )
    }

    /// Parses and persists both MIDI learn timeout and note echo hold timings.
    fn apply_midi_timings(&mut self) -> R<()> {
        let learn_ms = self.resolve_midi_learn_timeout_ms()?;
        let hold_raw = self.midi_note_hold_buf.trim();
        let hold_ms = if hold_raw.is_empty() {
            self.midi_note_hold_ms
        } else {
            hold_raw
                .parse::<u64>()
                .map_err(|_| "MIDI note hold must be a non-negative integer in milliseconds.".to_owned())?
        };
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("midi.learn_timeout_ms={learn_ms}"),
        ])?;
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("midi.note_hold_ms={hold_ms}"),
        ])?;
        self.midi_learn_timeout_ms = learn_ms;
        self.midi_learn_timeout_buf = learn_ms.to_string();
        self.midi_note_hold_ms = hold_ms;
        self.midi_note_hold_buf = hold_ms.to_string();
        self.run_midi(
            serde_json::json!({ "action": "feedback", "note_hold_ms": hold_ms }),
            &format!("MIDI timings saved (learn {learn_ms} ms, note hold {hold_ms} ms)."),
        )
    }

    /// Starts background MIDI listening after Learn is armed so a real press
    /// on the selected input port binds automatically without blocking the UI.
    fn start_midi_learn_listener(&mut self) {
        self.stop_midi_listener();
        let timeout_ms = match self.resolve_midi_learn_timeout_ms() {
            Ok(ms) => ms,
            Err(error) => {
                self.midi_note = error;
                return;
            }
        };
        let chosen = if !self.midi_input_device.trim().is_empty() {
            Some(self.midi_input_device.trim().to_owned())
        } else {
            self.midi_inputs.first().map(|(id, _)| id.clone())
        };
        let Some(port_id) = chosen else {
            self.midi_note = format!(
                "Learning armed ({timeout_ms} ms window); no MIDI input port is detected on this host."
            );
            return;
        };
        let port_label = midi_port_label(&self.midi_inputs, &port_id);
        match self.mcp.start_midi_learn_listen(Some(port_id), timeout_ms) {
            Ok((stop, rx)) => {
                self.midi_listener = Some(MidiListenSession { stop, rx });
                self.midi_note = format!(
                    "Listening on {port_label} ({timeout_ms} ms): press a MIDI control to bind it."
                );
            }
            Err(error) => {
                self.midi_note = format!("Learning armed, but could not listen: {error}");
            }
        }
    }

    /// Selects the previous or next MIDI input/output port and persists the
    /// choice in runtime settings.
    fn step_midi_port(&mut self, output: bool, delta: isize) -> R<()> {
        let ports = if output {
            &self.midi_outputs
        } else {
            &self.midi_inputs
        };
        let key = if output {
            "midi.output_device"
        } else {
            "midi.input_device"
        };
        if ports.is_empty() {
            self.midi_note = if output {
                "No MIDI output ports are published by this host.".into()
            } else {
                "No MIDI input ports are published by this host.".into()
            };
            return Ok(());
        }
        let current = if output {
            self.midi_output_device.as_str()
        } else {
            self.midi_input_device.as_str()
        };
        let next_idx = match ports.iter().position(|(id, _)| id == current) {
            Some(idx) => {
                let len = ports.len() as isize;
                (((idx as isize + delta) % len) + len) % len
            }
            None => 0,
        } as usize;
        let (id, name) = ports[next_idx].clone();
        let _ = crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("{key}={id}"),
        ])?;
        if output {
            self.midi_output_device = id;
            self.midi_note = format!("Selected MIDI output {name}.");
        } else {
            self.midi_input_device = id;
            self.midi_note = format!("Selected MIDI input {name}.");
        }
        Ok(())
    }

    /// The control-surface panel's own actions. Each one runs the same
    /// operation the command line and the served surface run, so a pad the
    /// user binds in the window is the pad the surface sends.
    fn midi_action(&mut self, action: &str) -> R<()> {
        match action {
            "close" => {
                self.stop_midi_listener();
                self.midi_open = false;
                self.midi_catalog_open = false;
                self.midi_editing.clear();
            }
            "reload" => {
                self.refresh_midi_state();
                self.midi_note = "Reloaded MIDI ports, action catalog, and saved mapping.".into();
            }
            "input_prev" => self.step_midi_port(false, -1)?,
            "input_next" => self.step_midi_port(false, 1)?,
            "output_prev" => self.step_midi_port(true, -1)?,
            "output_next" => self.step_midi_port(true, 1)?,
            "learn_timeout_dec" => {
                let current = self.midi_learn_timeout_buf.trim().parse::<u64>().unwrap_or(self.midi_learn_timeout_ms);
                let step = if current <= 5_000 { 1_000 } else { 5_000 };
                let next = current.saturating_sub(step).max(1_000);
                self.midi_learn_timeout_buf = next.to_string();
                let ms = self.resolve_midi_learn_timeout_ms()?;
                self.midi_note = format!("MIDI learn timeout set to {ms} ms.");
            }
            "learn_timeout_inc" => {
                let current = self.midi_learn_timeout_buf.trim().parse::<u64>().unwrap_or(self.midi_learn_timeout_ms);
                let step = if current < 5_000 { 1_000 } else { 5_000 };
                let next = current.saturating_add(step);
                self.midi_learn_timeout_buf = next.to_string();
                let ms = self.resolve_midi_learn_timeout_ms()?;
                self.midi_note = format!("MIDI learn timeout set to {ms} ms.");
            }
            "note_hold_dec" => {
                let current = self.midi_note_hold_buf.trim().parse::<u64>().unwrap_or(self.midi_note_hold_ms);
                let next = current.saturating_sub(20);
                self.apply_midi_note_hold_ms(next)?;
            }
            "note_hold_inc" => {
                let current = self.midi_note_hold_buf.trim().parse::<u64>().unwrap_or(self.midi_note_hold_ms);
                let next = current.saturating_add(20);
                self.apply_midi_note_hold_ms(next)?;
            }
            "timings_apply" => {
                self.midi_editing.clear();
                self.apply_midi_timings()?;
            }
            "trigger_prev" => {
                if !self.midi_catalog_triggers.is_empty() {
                    self.midi_catalog_trigger_idx = self
                        .midi_catalog_trigger_idx
                        .checked_sub(1)
                        .unwrap_or(self.midi_catalog_triggers.len() - 1);
                    let (template, detail) =
                        self.midi_catalog_triggers[self.midi_catalog_trigger_idx].clone();
                    self.midi_trigger_buf = template;
                    self.midi_note = format!("Trigger template: {detail}");
                }
            }
            "trigger_next" => {
                if !self.midi_catalog_triggers.is_empty() {
                    self.midi_catalog_trigger_idx =
                        (self.midi_catalog_trigger_idx + 1) % self.midi_catalog_triggers.len();
                    let (template, detail) =
                        self.midi_catalog_triggers[self.midi_catalog_trigger_idx].clone();
                    self.midi_trigger_buf = template;
                    self.midi_note = format!("Trigger template: {detail}");
                }
            }
            "catalog_action_prev" => {
                if !self.midi_catalog_actions.is_empty() {
                    self.midi_catalog_action_idx = self
                        .midi_catalog_action_idx
                        .checked_sub(1)
                        .unwrap_or(self.midi_catalog_actions.len() - 1);
                    let (kind, detail) =
                        self.midi_catalog_actions[self.midi_catalog_action_idx].clone();
                    self.midi_target_buf = kind.clone();
                    self.midi_note = format!("Target action {kind}: {detail}");
                }
            }
            "catalog_action_next" => {
                if !self.midi_catalog_actions.is_empty() {
                    self.midi_catalog_action_idx =
                        (self.midi_catalog_action_idx + 1) % self.midi_catalog_actions.len();
                    let (kind, detail) =
                        self.midi_catalog_actions[self.midi_catalog_action_idx].clone();
                    self.midi_target_buf = kind.clone();
                    self.midi_note = format!("Target action {kind}: {detail}");
                }
            }
            "learn_cancel" => {
                self.stop_midi_listener();
                self.run_midi(serde_json::json!({ "action": "learn_cancel" }), "Cancelled MIDI learn.")?;
            }
            "scroll_prev" => self.midi_scroll = self.midi_scroll.saturating_sub(1),
            "scroll_next" => self.midi_scroll = self.midi_scroll.saturating_add(1),
            "catalog_scroll_prev" => {
                self.midi_catalog_scroll = self.midi_catalog_scroll.saturating_sub(1);
            }
            "catalog_scroll_next" => {
                self.midi_catalog_scroll = self.midi_catalog_scroll.saturating_add(1);
            }
            _ if action.starts_with("pick_action:") => {
                if let Ok(idx) = action["pick_action:".len()..].parse::<usize>() {
                    if let Some((kind, detail)) = self.midi_catalog_actions.get(idx).cloned() {
                        self.midi_catalog_action_idx = idx;
                        self.midi_target_buf = kind.clone();
                        self.midi_catalog_open = false;
                        self.midi_note = format!("Selected target action {kind} ({detail}).");
                    }
                }
            }
            _ if action.starts_with("pick_trigger:") => {
                if let Ok(idx) = action["pick_trigger:".len()..].parse::<usize>() {
                    if let Some((template, detail)) = self.midi_catalog_triggers.get(idx).cloned() {
                        self.midi_catalog_trigger_idx = idx;
                        self.midi_trigger_buf = template.clone();
                        self.midi_catalog_open = false;
                        self.midi_note = format!("Selected trigger {template} ({detail}).");
                    }
                }
            }
            "profile_prev" => {
                if !self.midi_profiles.is_empty() {
                    self.midi_profile_idx = self
                        .midi_profile_idx
                        .checked_sub(1)
                        .unwrap_or(self.midi_profiles.len() - 1);
                    self.midi_profile_buf = self.midi_profiles[self.midi_profile_idx].clone();
                }
            }
            "profile_next" => {
                if !self.midi_profiles.is_empty() {
                    self.midi_profile_idx = (self.midi_profile_idx + 1) % self.midi_profiles.len();
                    self.midi_profile_buf = self.midi_profiles[self.midi_profile_idx].clone();
                }
            }
            _ if action.starts_with("action:") => {
                let command = &action["action:".len()..];
                let Some(request) = midi_request_for(
                    command,
                    &self.midi_profile_name(),
                    self.midi_trigger_buf.trim(),
                    self.midi_target_buf.trim(),
                    self.midi_feedback,
                ) else {
                    return Ok(());
                };
                if command == "midi_actions" {
                    match self.mcp.run_midi_control(&request) {
                        Ok(response) => {
                            let (actions, triggers) = parse_midi_catalog(&response);
                            self.midi_catalog_actions = actions;
                            self.midi_catalog_triggers = triggers;
                            self.midi_catalog_open = !self.midi_catalog_open;
                            self.midi_catalog_scroll = 0;
                            self.midi_note = format!(
                                "{} ({} actions, {} trigger kinds).",
                                midi_command_note(command),
                                self.midi_catalog_actions.len(),
                                self.midi_catalog_triggers.len(),
                            );
                        }
                        Err(error) => {
                            self.midi_note = error.clone();
                            return Err(error);
                        }
                    }
                    return Ok(());
                }
                self.run_midi(request, midi_command_note(command))?;
                if command == "midi_learn" {
                    self.start_midi_learn_listener();
                }
            }
            _ if action.starts_with("edit:") => {
                self.midi_editing = action["edit:".len()..].into();
                self.all = true;
            }
            _ => {}
        }
        Ok(())
    }
}

/// Formats the selected MIDI port label for display in the panel.
pub(crate) fn midi_port_label(ports: &[(String, String)], selected: &str) -> String {
    let selected = selected.trim();
    if !selected.is_empty() {
        if let Some((_, name)) = ports.iter().find(|(id, _)| id == selected) {
            return name.clone();
        }
        return selected.to_owned();
    }
    ports
        .first()
        .map(|(_, name)| format!("{name} (auto)"))
        .unwrap_or_else(|| "None detected".to_owned())
}

/// Compact summary listing the enumerated MIDI input and output device ports.
pub(crate) fn midi_ports_summary(
    inputs: &[(String, String)],
    outputs: &[(String, String)],
) -> String {
    let format_list = |ports: &[(String, String)]| -> String {
        if ports.is_empty() {
            "none".to_owned()
        } else {
            ports
                .iter()
                .map(|(_, name)| name.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        }
    };
    format!(
        "Detected ports — In: {}   |   Out: {}",
        format_list(inputs),
        format_list(outputs)
    )
}

/// The request one declared panel command sends. The panel and the widget
/// declaration name the same commands, so a command the declaration carries
/// always has a request behind it.
pub(crate) fn midi_request_for(
    command: &str,
    profile: &str,
    trigger: &str,
    target: &str,
    feedback: bool,
) -> Option<serde_json::Value> {
    match command {
        "midi_bind" => Some(serde_json::json!({
            "action": "bind",
            "profile": profile,
            "trigger": trigger,
            "target": target,
        })),
        "midi_learn" => Some(serde_json::json!({
            "action": "learn_start",
            "profile": profile,
            "target": target,
        })),
        "midi_unbind" => Some(serde_json::json!({
            "action": "unbind",
            "profile": profile,
            "trigger": trigger,
        })),
        "midi_profile_save" => Some(serde_json::json!({
            "action": "profile_save",
            "name": profile,
        })),
        "midi_profile_activate" => Some(serde_json::json!({
            "action": "profile_activate",
            "name": profile,
        })),
        "midi_feedback_toggle" => Some(serde_json::json!({
            "action": "feedback",
            "enabled": !feedback,
        })),
        "midi_actions" => Some(serde_json::json!({
            "action": "actions",
        })),
        _ => None,
    }
}

/// Parses the JSON answer of `midi_control` `"actions"` into ordered
/// `(action_kind, argument_summary)` and `(trigger_template, description)`
/// lists for the MIDI control surface panel.
pub(crate) fn parse_midi_catalog(
    response: &serde_json::Value,
) -> (Vec<(String, String)>, Vec<(String, String)>) {
    let mut actions = Vec::new();
    if let Some(list) = response.get("actions").and_then(serde_json::Value::as_array) {
        for item in list {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let Some(kind) = obj.get("kind").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let params: Vec<&str> = obj
                .keys()
                .map(String::as_str)
                .filter(|key| *key != "kind")
                .collect();
            let detail = if params.is_empty() {
                "no arguments".to_owned()
            } else {
                format!("args: {}", params.join(", "))
            };
            actions.push((kind.to_owned(), detail));
        }
    }
    let mut triggers = Vec::new();
    if let Some(map) = response
        .get("triggers")
        .and_then(serde_json::Value::as_object)
    {
        for (kind, spec) in map {
            let (template, detail) = match kind.as_str() {
                "note" => (
                    "note:36".to_owned(),
                    format!(
                        "note {} (ch {})",
                        spec["note"].as_str().unwrap_or("0-127"),
                        spec["channel"].as_str().unwrap_or("1-16")
                    ),
                ),
                "cc" => (
                    "cc:74".to_owned(),
                    format!(
                        "controller {} (ch {})",
                        spec["controller"].as_str().unwrap_or("0-127"),
                        spec["channel"].as_str().unwrap_or("1-16")
                    ),
                ),
                "prog" => (
                    "prog:0".to_owned(),
                    format!(
                        "program {} (ch {})",
                        spec["program"].as_str().unwrap_or("0-127"),
                        spec["channel"].as_str().unwrap_or("1-16")
                    ),
                ),
                "bend" => (
                    "bend:*".to_owned(),
                    format!(
                        "pitch bend {} (ch {})",
                        spec["value"].as_str().unwrap_or("0-16383"),
                        spec["channel"].as_str().unwrap_or("1-16")
                    ),
                ),
                "press" => (
                    "press:*".to_owned(),
                    format!(
                        "pressure {} (ch {})",
                        spec["value"].as_str().unwrap_or("0-127"),
                        spec["channel"].as_str().unwrap_or("1-16")
                    ),
                ),
                "sys" => {
                    let events = spec["events"]
                        .as_array()
                        .map(|arr| {
                            arr.iter()
                                .filter_map(serde_json::Value::as_str)
                                .collect::<Vec<_>>()
                                .join(", ")
                        })
                        .unwrap_or_default();
                    ("sys:start".to_owned(), format!("system: {events}"))
                }
                other => (format!("{other}:*"), format!("{other} trigger")),
            };
            triggers.push((template, detail));
        }
    }
    (actions, triggers)
}

/// The line the panel prints when a command ran.
pub(crate) fn midi_command_note(command: &str) -> &'static str {
    match command {
        "midi_bind" => "Bound the trigger to the target action.",
        "midi_learn" => "Learning armed: the next message the surface sends is bound.",
        "midi_unbind" => "Removed the binding.",
        "midi_profile_save" => "Saved the profile.",
        "midi_profile_activate" => "Activated the profile.",
        "midi_feedback_toggle" => "Switched the feedback switch.",
        "midi_actions" => "Loaded the MIDI action and trigger catalog",
        _ => "",
    }
}
