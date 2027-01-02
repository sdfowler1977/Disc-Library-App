// Subtitle controls share the operations form's keyboard, picker, dispatch
// and settings layers. A match button selects an ID, never a list offset.
impl OperationPanel {
    fn subtitle_defaults(&mut self) -> R<()> {
        self.workers.clear();
        self.timeout.clear();
        self.output.clear();
        let settings = crate::engine_cli::subtitle_panel_defaults()?;
        for (key, value) in settings.as_object().into_iter().flatten() {
            if let Some(field) = self.field_mut(key) {
                *field = value
                    .as_str()
                    .map(str::to_owned)
                    .unwrap_or_else(|| value.to_string());
            }
        }
        Ok(())
    }

    fn subtitle_edit(&mut self, key: &str) {
        self.fields.remove("overwrite");
        if key == "delivery" {
            self.output.clear();
        }
        if matches!(
            key,
            "source" | "title" | "year" | "language" | "identity" | "service" | "online"
        ) {
            self.fields.remove("match_id");
            self.last_response = None;
            self.result.clear();
            self.job_page = 0;
        }
    }
}

/// Readable subtitle overlay layout strictly contained within the preview
/// viewport's title-safe area. Long cues never drop text, never overflow the
/// viewport, and never shrink below a readable font height.
struct SubtitleOverlayLayout {
    panel_x: i32,
    panel_y: i32,
    panel_w: i32,
    panel_h: i32,
    text_x: i32,
    text_y: i32,
    text_w: i32,
    font_px: i32,
    line_h: i32,
    page: usize,
    pages: Vec<Vec<String>>,
    show_page_indicator: bool,
}

/// Minimum readable font height in logical pixels:
/// - Matches the 1:1 9 px cell height of `ui_font::glyph_6x9` (`src/ui_font.rs`)
/// - Matches the 50% minimum font scale of the 18 px standard size on 360p
///   (FCC 47 CFR §79.103(c)(1) / W3C WebVTT §6.1 `5vh`).
const SUBTITLE_MIN_FONT_PX: i32 = 9;

fn push_measured_word(
    word: &str,
    max_width: i32,
    font_px: i32,
    out: &mut Vec<String>,
    current: &mut String,
) {
    for ch in word.chars() {
        current.push(ch);
        if current.chars().count() > 1
            && crate::ui_font::measure_width(current, font_px, true) > max_width
        {
            current.pop();
            out.push(std::mem::take(current));
            current.push(ch);
        }
    }
}

fn wrap_subtitle_text(text: &str, max_width: i32, font_px: i32) -> Vec<String> {
    let limit = max_width.max(1);
    let mut out = Vec::new();
    for raw_line in text.lines() {
        let mut current = String::new();
        for word in raw_line.split_whitespace() {
            if current.is_empty() {
                if crate::ui_font::measure_width(word, font_px, true) <= limit {
                    current.push_str(word);
                } else {
                    push_measured_word(word, limit, font_px, &mut out, &mut current);
                }
            } else {
                let candidate = format!("{current} {word}");
                if crate::ui_font::measure_width(&candidate, font_px, true) <= limit {
                    current = candidate;
                } else {
                    out.push(std::mem::take(&mut current));
                    if crate::ui_font::measure_width(word, font_px, true) <= limit {
                        current.push_str(word);
                    } else {
                        push_measured_word(word, limit, font_px, &mut out, &mut current);
                    }
                }
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
    }
    out
}

fn layout_subtitle_overlay(
    viewport: crate::preview_viewport::Rect,
    cues: &[crate::captions_engine::Cue],
    ms: u64,
    page_override: Option<usize>,
) -> Option<SubtitleOverlayLayout> {
    if viewport.w <= 0 || viewport.h <= 0 {
        return None;
    }
    let active: Vec<&crate::captions_engine::Cue> = cues
        .iter()
        .filter(|cue| cue.start_ms <= ms && ms < cue.end_ms)
        .collect();
    if active.is_empty() {
        return None;
    }

    // ITU-R BT.1845-1 / EBU R 95 / SMPTE ST 2046-1 90% title-safe area
    // (5% margin on each edge of the actual preview viewport).
    let margin_x = viewport.w / 20;
    let margin_y = viewport.h / 20;
    let safe_x = viewport.x + margin_x;
    let safe_y = viewport.y + margin_y;
    let safe_w = (viewport.w - 2 * margin_x).max(1);
    let safe_h = (viewport.h - 2 * margin_y).max(1);

    // W3C WebVTT §6.1 default font size is 5vh (viewport.h / 20; 18 px on 360p,
    // matching 3GPP TS 26.245 tx3g fontSize = 18).
    // CTA-708 / FCC 47 CFR §79.102(e) defines standard character height as 1/15
    // of safe-title height (15 rows) and small pen size at 32/42 of standard.
    let std_font = (viewport.h / 20).max(SUBTITLE_MIN_FONT_PX);
    let std_line = (safe_h / 15).max(std_font);
    let small_font = (std_font * 32 / 42).max(SUBTITLE_MIN_FONT_PX);
    let small_line = (std_line * 32 / 42).max(small_font);

    let wrap_all = |text_w: i32, font_px: i32| -> Vec<String> {
        let mut lines = Vec::new();
        for cue in &active {
            lines.extend(wrap_subtitle_text(&cue.text, text_w, font_px));
        }
        lines
    };

    let std_pad_x = std_font / 2;
    let std_pad_y = std_font / 4;
    let std_text_w = (safe_w - 2 * std_pad_x).max(1);
    let std_avail_h = (safe_h - 2 * std_pad_y).max(std_line);
    let std_lines = wrap_all(std_text_w, std_font);
    if std_lines.is_empty() {
        return None;
    }

    let (font_px, line_h, pad_x, pad_y, text_w, avail_h, pages, show_page_indicator) =
        if (std_lines.len() as i32).saturating_mul(std_line) <= std_avail_h {
            (
                std_font,
                std_line,
                std_pad_x,
                std_pad_y,
                std_text_w,
                std_avail_h,
                vec![std_lines],
                false,
            )
        } else {
            let sm_pad_x = small_font / 2;
            let sm_pad_y = small_font / 4;
            let sm_text_w = (safe_w - 2 * sm_pad_x).max(1);
            let sm_avail_h = (safe_h - 2 * sm_pad_y).max(small_line);
            let sm_lines = wrap_all(sm_text_w, small_font);
            if (sm_lines.len() as i32).saturating_mul(small_line) <= sm_avail_h {
                (
                    small_font,
                    small_line,
                    sm_pad_x,
                    sm_pad_y,
                    sm_text_w,
                    sm_avail_h,
                    vec![sm_lines],
                    false,
                )
            } else {
                let max_rows = (sm_avail_h / small_line).max(1) as usize;
                let indicator = max_rows > 1;
                let rows_per_page = if indicator { max_rows - 1 } else { 1 };
                let pages = sm_lines
                    .chunks(rows_per_page)
                    .map(|chunk| chunk.to_vec())
                    .collect::<Vec<_>>();
                (
                    small_font, small_line, sm_pad_x, sm_pad_y, sm_text_w, sm_avail_h, pages,
                    indicator,
                )
            }
        };

    let page = if pages.len() <= 1 {
        0
    } else if let Some(manual) = page_override {
        manual.min(pages.len() - 1)
    } else {
        let span_start = active.iter().map(|c| c.start_ms).min().unwrap_or(ms);
        let span_end = active
            .iter()
            .map(|c| c.end_ms)
            .max()
            .unwrap_or(ms.saturating_add(1));
        let span_dur = span_end.saturating_sub(span_start).max(1);
        let elapsed = ms.saturating_sub(span_start);
        ((u128::from(elapsed) * pages.len() as u128) / u128::from(span_dur))
            .min((pages.len() - 1) as u128) as usize
    };

    let rendered_rows =
        pages[page].len() as i32 + i32::from(show_page_indicator && pages.len() > 1);
    let content_h = (rendered_rows * line_h).min(avail_h);
    let panel_h = (content_h + 2 * pad_y).min(safe_h);
    let panel_y = (safe_y + safe_h - panel_h).max(safe_y);
    Some(SubtitleOverlayLayout {
        panel_x: safe_x,
        panel_y,
        panel_w: safe_w,
        panel_h,
        text_x: safe_x + pad_x,
        text_y: panel_y + pad_y,
        text_w,
        font_px,
        line_h,
        page,
        pages,
        show_page_indicator,
    })
}

impl App {
    fn draw_subtitle_overlay(
        &mut self,
        c: &mut Canvas,
        viewport: crate::preview_viewport::Rect,
        bar_y: i32,
        ms: u64,
    ) {
        let Some(layout) = layout_subtitle_overlay(
            viewport,
            &self.operation.subtitle_cues,
            ms,
            self.operation.subtitle_page,
        ) else {
            self.operation.subtitle_pages = 0;
            return;
        };
        self.operation.subtitle_pages = layout.pages.len();
        if layout.pages.len() <= 1 {
            self.operation.subtitle_page = None;
        }
        let radius = (layout.font_px / 4).max(1);
        c.panel(
            layout.panel_x,
            layout.panel_y,
            layout.panel_w,
            layout.panel_h,
            radius,
            0x10161d,
            0x10161d,
        );
        for (i, line) in layout.pages[layout.page].iter().enumerate() {
            c.center(
                layout.text_x,
                layout.text_y + i as i32 * layout.line_h,
                layout.text_w,
                layout.line_h,
                line,
                layout.font_px,
                true,
                WHITE,
            );
        }
        if layout.pages.len() > 1 {
            if layout.show_page_indicator {
                let row = layout.pages[layout.page].len() as i32;
                let indicator = format!("Page {} of {}", layout.page + 1, layout.pages.len());
                c.center(
                    layout.text_x,
                    layout.text_y + row * layout.line_h,
                    layout.text_w,
                    layout.line_h,
                    &indicator,
                    layout.font_px,
                    false,
                    SOFT,
                );
            }
            if self.viewing.is_none() {
                self.btn(
                    c,
                    viewport.x + 418,
                    bar_y,
                    96,
                    34,
                    if layout.page > 0 { "pv:sub_prev" } else { "" },
                    "Prev page",
                    0,
                );
                self.btn(
                    c,
                    viewport.x + 522,
                    bar_y,
                    96,
                    34,
                    if layout.page + 1 < layout.pages.len() {
                        "pv:sub_next"
                    } else {
                        ""
                    },
                    "Next page",
                    0,
                );
            }
        }
    }

    fn subtitle_action(&mut self, command: &str) -> R<()> {
        if command == "cancel" {
            if let Some(cancel) = &self.operation.subtitle_search_cancel {
                cancel.store(true, std::sync::atomic::Ordering::Release);
                self.operation.result = "Cancelling…".into();
            }
            return Ok(());
        }
        if self.operation.running {
            return Ok(());
        }
        if command == "preview" {
            let saved = self
                .operation
                .last_response
                .as_ref()
                .filter(|v| v["status"] == "saved")
                .ok_or("Save a subtitle track first")?;
            let output = saved["output"].as_str().ok_or("Missing subtitle output")?;
            let video = if saved["delivery"] == "embed" {
                output
            } else {
                saved["source"].as_str().ok_or("Missing subtitle video")?
            };
            self.operation.subtitle_cues =
                disc_library::subtitle_search::preview_cues(std::path::Path::new(output))?;
            self.operation.subtitle_visible = true;
            self.operation.subtitle_page = None;
            self.operation.subtitle_pages = 0;
            self.operation.preview = Some(PathBuf::from(video));
            self.operation.previewing = true;
            self.preview_for(Some(0));
            return Ok(());
        }
        if command == "library" {
            let catalog = crate::library_catalog::Catalog::open(
                &crate::engine_cli::library_catalog_config().catalog_dir,
            )?;
            // Picker state is local to the panel. Operation rows are sent
            // with the request, which needs only the selected video path.
            self.operation.subtitle_library = catalog
                .entries()
                .values()
                .map(|entry| OperationValue::String(entry.path.clone()))
                .collect();
            self.operation.job_page = 0;
            return self.operation_action_inner("op:fields:2");
        }
        let (choice, index) = command
            .split_once(':')
            .ok_or("Choose a subtitle or video")?;
        let index = index.parse::<usize>().map_err(|_| "Choose a current row")?;
        match choice {
            "media" => {
                let source = self
                    .operation
                    .subtitle_library
                    .get(index)
                    .and_then(OperationValue::as_str)
                    .ok_or("Refresh the library")?
                    .to_owned();
                self.operation.subtitle_edit("source");
                self.operation.source = source;
                self.operation.fields.remove("title");
                self.operation.fields.remove("year");
                self.operation.output.clear();
                self.operation_action_inner("op:action:search")
            }
            "choose" => {
                let id = self
                    .operation
                    .last_response
                    .as_ref()
                    .and_then(|r| r["matches"][index]["id"].as_str())
                    .ok_or("Search for subtitles first")?
                    .to_owned();
                self.operation.fields.insert("match_id".into(), id);
                self.operation.output.clear();
                self.operation_action_inner("op:action:download")
            }
            _ => Err("Unknown subtitle selection".into()),
        }
    }

    fn subtitle_choices(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        field: &str,
        choices: &[(&str, &str)],
    ) {
        let col = (w + 6) / choices.len() as i32;
        for (i, &(value, label)) in choices.iter().enumerate() {
            let active = self.operation.field(field) == value;
            self.btn(
                c,
                x + i as i32 * col,
                y,
                col - 6,
                34,
                &format!("op:choice:{field}:{value}"),
                label,
                if active { 2 } else { 0 },
            );
        }
    }

    fn draw_subtitles(&mut self, c: &mut Canvas, x: i32, w: i32, bottom: i32) {
        let page = self.operation.field_page;
        let download = self.operation.action == "download";
        let running = self.operation.running;
        let col = (w + 9) / 4;
        for (i, (key, label, selected)) in [
            ("op:action:search", "Search", page == 0 && !download),
            ("op:action:download", "Download", page == 0 && download),
            ("op:fields:1", "Options", page == 1),
            ("op:subtitle:library", "Library", page == 2),
        ]
        .iter()
        .enumerate()
        {
            self.btn(
                c,
                x + i as i32 * col,
                220,
                col - 9,
                35,
                if running { "" } else { key },
                label,
                if *selected { 2 } else { 0 },
            );
        }
        if page == 2 {
            self.subtitle_rows(c, x, 272, w, bottom, true);
            return;
        }
        if page == 1 {
            c.txt(x, 277, w, "File identity", 15, true, WHITE);
            self.subtitle_choices(
                c,
                x,
                305,
                w,
                "identity",
                &[
                    ("prefer", "Prefer exact file"),
                    ("require", "Exact file only"),
                    ("off", "Skip file identity"),
                ],
            );
            c.txt(x, 350, w, "Online searches include the file size and fingerprint unless file identity is off.", 14, false, SOFT);
            c.txt(x, 390, w, "Resources", 15, true, WHITE);
            self.subtitle_choices(
                c,
                x,
                417,
                w,
                "resource_mode",
                &[
                    ("auto", "Use settings"),
                    ("standard", "Standard"),
                    ("performance", "Performance"),
                    ("yolo", "YOLO"),
                ],
            );
            let third = (w + 10) / 3;
            for (i, (key, label)) in [
                ("workers", "CPU workers · 0 for all"),
                ("timeout_ms", "Network timeout (ms)"),
                ("max_bytes", "Bytes per reply · 0 for auto"),
            ]
            .iter()
            .enumerate()
            {
                self.operation_field(c, x + i as i32 * third, 475, third - 10, key, label);
            }
            self.btn(c, x, 553, 180, 36, "op:fields:0", "Back to subtitles", 1);
            return;
        }
        let mut y = 270;
        if download {
            let id = self.operation.field("match_id").to_string();
            let source = self.operation.source.clone();
            c.txt(x, y, w, &source, 15, true, WHITE);
            y += 34;
            self.operation_field(c, x, y, w / 2 - 8, "match_id", "Selected match ID");
            c.txt(x + w / 2 + 6, y, w / 2 - 6, "Destination", 14, true, SOFT);
            self.subtitle_choices(
                c,
                x + w / 2 + 6,
                y + 22,
                w / 2 - 6,
                "delivery",
                &[("sidecar", "Sidecar"), ("embed", "Embed")],
            );
            y += 72;
            self.operation_field(
                c,
                x,
                y,
                w - 190,
                "output",
                "Output path · blank saves beside the video",
            );
            let overwrite = self.operation.effective_bool("overwrite");
            self.btn(
                c,
                x + w - 176,
                y + 22,
                176,
                35,
                "op:toggle:overwrite",
                if overwrite {
                    "Replace existing"
                } else {
                    "Keep existing"
                },
                if overwrite { 2 } else { 0 },
            );
            y += 72;
            if let Some(row) = self
                .operation
                .last_response
                .as_ref()
                .and_then(|r| r["matches"].as_array())
                .and_then(|rows| rows.iter().find(|m| m["id"] == id))
            {
                c.txt(x, y, w, &subtitle_label(row), 15, true, WHITE);
            } else {
                c.txt(
                    x,
                    y,
                    w,
                    "Search again to choose another release.",
                    15,
                    false,
                    SOFT,
                );
            }
            y += 36;
        } else {
            self.operation_field(c, x, y, w, "source", "Library video");
            y += 66;
            self.operation_field(c, x, y, w / 2 - 8, "title", "Title · blank uses the video");
            self.operation_field(c, x + w / 2 + 4, y, w / 4 - 10, "year", "Year · 0 for any");
            self.operation_field(
                c,
                x + 3 * w / 4 + 4,
                y,
                w / 4 - 4,
                "language",
                "Language code",
            );
            y += 66;
            self.operation_field(
                c,
                x,
                y,
                w - 190,
                "service",
                "Service URL or local catalog path",
            );
            let online = self.operation.effective_bool("online");
            self.btn(
                c,
                x + w - 176,
                y + 22,
                176,
                35,
                "op:toggle:online",
                if online {
                    "Online lookup on"
                } else {
                    "Online lookup off"
                },
                if online { 2 } else { 0 },
            );
            y += 71;
        }
        let result = &self.operation.result;
        c.txt(
            x,
            y + 8,
            w - 194,
            result,
            14,
            true,
            if result.starts_with("Error") || result.starts_with("No subtitle") {
                AMBER
            } else {
                CYAN
            },
        );
        let label = if download {
            "Save subtitles"
        } else {
            "Find subtitles"
        };
        self.btn(
            c,
            x + w - 176,
            y,
            176,
            36,
            if running {
                "op:subtitle:cancel"
            } else {
                "op:execute"
            },
            if running { "Cancel" } else { label },
            1,
        );
        if !download && !running {
            self.subtitle_rows(c, x, y + 46, w, bottom, false);
        } else if download
            && self
                .operation
                .last_response
                .as_ref()
                .is_some_and(|r| r["status"] == "saved")
        {
            self.btn(
                c,
                x + w - 176,
                y + 46,
                176,
                36,
                "op:subtitle:preview",
                "Preview subtitles",
                2,
            );
        }
    }

    fn subtitle_rows(
        &mut self,
        c: &mut Canvas,
        x: i32,
        mut y: i32,
        w: i32,
        bottom: i32,
        library: bool,
    ) {
        let rows = if library {
            Some(&self.operation.subtitle_library)
        } else {
            self.operation
                .last_response
                .as_ref()
                .and_then(|v| v["matches"].as_array())
        };
        let Some(rows) = rows else { return };
        if rows.is_empty() {
            if library {
                c.txt(
                    x,
                    y,
                    w,
                    "Refresh the library catalog, or choose a video on the Search tab.",
                    15,
                    false,
                    SOFT,
                );
            }
            return;
        }
        let height = 58;
        let count = ((bottom - y - 38) / height).max(1) as usize;
        let pages = rows.len().div_ceil(count);
        let page = self.operation.job_page.min(pages - 1);
        let visible = rows
            .iter()
            .enumerate()
            .skip(page * count)
            .take(count)
            .map(|(i, row)| (i, row.clone()))
            .collect::<Vec<_>>();
        if pages > 1 {
            c.txt(
                x,
                y + 4,
                w - 200,
                &format!("Page {} of {pages}", page + 1),
                14,
                false,
                SOFT,
            );
            if page > 0 {
                self.btn(
                    c,
                    x + w - 180,
                    y,
                    86,
                    30,
                    &format!("op:jobs:{}", page - 1),
                    "Previous",
                    0,
                );
            }
            if page + 1 < pages {
                self.btn(
                    c,
                    x + w - 86,
                    y,
                    86,
                    30,
                    &format!("op:jobs:{}", page + 1),
                    "Next",
                    0,
                );
            }
            y += 38;
        }
        for (i, row) in visible {
            let (name, detail, key) = if library {
                let path = row.as_str().unwrap_or_default();
                let file = std::path::Path::new(path)
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or(path);
                (
                    file.to_owned(),
                    path.to_owned(),
                    format!("op:subtitle:media:{i}"),
                )
            } else {
                let relation = if row["exact_file"] == true {
                    "Exact file"
                } else {
                    "Title match"
                };
                (
                    subtitle_label(&row),
                    format!("{relation}   ·   {}", row["id"].as_str().unwrap_or("")),
                    format!("op:subtitle:choose:{i}"),
                )
            };
            c.panel(x, y, w, height - 5, 7, FIELD, LINE);
            c.txt(x + 12, y + 6, w - 151, &name, 15, true, WHITE);
            c.txt(x + 12, y + 29, w - 151, &detail, 13, false, SOFT);
            self.btn(c, x + w - 122, y + 9, 110, 34, &key, "Select", 0);
            y += height;
        }
    }
}

fn subtitle_label(row: &OperationValue) -> String {
    let title = row["title"].as_str().unwrap_or("");
    let year = row["year"]
        .as_u64()
        .map(|n| format!(" ({n})"))
        .unwrap_or_default();
    let release = row["release"].as_str().unwrap_or("");
    let language = row["language"].as_str().unwrap_or("");
    let format = row["format"].as_str().unwrap_or("").to_ascii_uppercase();
    format!("{title}{year}   ·   {language}   ·   {format}   {release}")
}
