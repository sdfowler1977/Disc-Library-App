// The Series Planner page: order the discs of one series, number its
// episodes, name the box-set library and check the planned box set against
// the volume it is written to. Included inside ui.rs; matches the existing
// dark-slate PANEL/FIELD/CYAN/AMBER UI style.
//
// Every fact drawn here is read back from the engine. The library plan comes
// from the series planner and the capacity verdict from the volume itself, so
// the page restates none of them and shows the engine's refusal when the
// engine gives one.

/// The Series Planner page's state: the two shipped widget surfaces the page
/// drives, the request the operator typed and what the engine answered.
struct SeriesPanel {
    /// The series planner widget, bound to the series engine.
    planner: crate::series_widgets::SeriesPlannerSurface,
    /// The delivery profile widget, bound to the delivery engine.
    profiles: crate::series_widgets::DeliveryProfilesSurface,
    /// Which field keyboard input routes to. Empty when no field is focused.
    editing: String,
    /// The series name the plan is written under.
    show: String,
    /// The year the show folder carries; empty when the year is unknown.
    year: String,
    /// The season the discs carry when their labels do not name one.
    season: String,
    /// The library root the plan is written for.
    destination: String,
    /// The container the planned episode files carry.
    extension: String,
    /// The request file the discs and their titles are read from.
    request_file: String,
    /// The library plan the engine returned, kept until the next one.
    plan: Option<crate::series_planner::Plan>,
    /// The last refusal, or the receipt of the last command.
    note: String,
}

impl Default for SeriesPanel {
    fn default() -> Self {
        Self {
            planner: crate::series_widgets::SeriesPlannerSurface::new(),
            profiles: crate::series_widgets::DeliveryProfilesSurface::new(),
            editing: String::new(),
            show: String::new(),
            year: String::new(),
            season: String::new(),
            destination: String::new(),
            extension: String::new(),
            request_file: String::new(),
            plan: None,
            note: String::new(),
        }
    }
}

impl SeriesPanel {
    /// The editable field the page routes keyboard input to.
    fn field_mut(&mut self, key: &str) -> Option<&mut String> {
        match key {
            "series_show" => Some(&mut self.show),
            "series_year" => Some(&mut self.year),
            "series_season" => Some(&mut self.season),
            "series_dest" => Some(&mut self.destination),
            "series_ext" => Some(&mut self.extension),
            "series_request" => Some(&mut self.request_file),
            _ => None,
        }
    }

    /// Route keyboard input into the focused field, dropping control keys.
    fn input(&mut self, s: &str) {
        if let Some(field) = self.field_mut(&self.editing.clone()) {
            for ch in s.chars() {
                if ch == '\u{8}' {
                    field.pop();
                } else if !ch.is_control() {
                    field.push(ch);
                }
            }
        }
    }

    /// The request the form describes.
    ///
    /// The discs come from the request file the form names, because only a
    /// disc read carries a title inventory; the series name, the year, the
    /// season, the library root and the container come from the form and
    /// override whatever the file carries. Resolution and parsing go through
    /// the engine's own `request_of` entry point, so the form, the Operations
    /// panel, the command line and the RPC surface share one contract.
    fn request(&self) -> R<crate::series_planner::PlannerRequest> {
        let mut value = serde_json::Map::new();
        let named = self.request_file.trim();
        if !named.is_empty() {
            value.insert("request_file".into(), serde_json::json!(named));
        }
        if !self.show.trim().is_empty() {
            value.insert("show".into(), serde_json::json!(self.show.trim()));
        }
        if !self.year.trim().is_empty() {
            let year = self
                .year
                .trim()
                .parse::<u16>()
                .map_err(|_| "Year must be a whole number.".to_owned())?;
            value.insert("year".into(), serde_json::json!(year));
        }
        if !self.season.trim().is_empty() {
            let season = self
                .season
                .trim()
                .parse::<i32>()
                .map_err(|_| "Season must be a whole number.".to_owned())?;
            value.insert("season".into(), serde_json::json!(season));
        }
        if !self.destination.trim().is_empty() {
            value.insert(
                "destination".into(),
                serde_json::json!(self.destination.trim()),
            );
        }
        if !self.extension.trim().is_empty() {
            value.insert("extension".into(), serde_json::json!(self.extension.trim()));
        }
        crate::series_planner::request_of(&serde_json::Value::Object(value))
    }
}

impl App {
    /// Draw the Series Planner page.
    fn draw_series_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let top = 118;
        let bottom = h - 56;
        let ph = bottom - top;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        // Page header: the title and the page's own way back. The tab strip
        // carries no tab for this page, so Back is the only way off it.
        c.icon(33, top - 30, "queue", CYAN);
        c.txt(57, top - 42, 320, "Series planner", 21, true, WHITE);
        let subtitle_w = w - 572;
        if subtitle_w > 0 {
            c.txt(
                392,
                top - 38,
                subtitle_w,
                "Order the discs, number the episodes and check the box set.",
                14,
                false,
                MUTED,
            );
        }
        self.btn(c, w - 164, top - 44, 140, 28, "close", "Back", 0);

        // Left column: the request the plan is built from. The row height is
        // fixed so the whole request, primary buttons, and declared planner
        // actions fit the smallest window the product supports without overlap.
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        let x = 48;
        let sw = lw - 48;
        c.txt(x, top + 12, sw, "Series request", 15, true, WHITE);
        let mut y = top + 34;
        self.series_field(c, x, sw, &mut y, "series_show", "Series name", false);
        // Place the short numeric Year and Season inputs side-by-side on one
        // row so all declared planner action buttons stay visible at 920x610.
        let half_gap = 12;
        let half_w = (sw - half_gap) / 2;
        let mut year_y = y;
        self.series_field(c, x, half_w, &mut year_y, "series_year", "Year", false);
        self.series_field(
            c,
            x + half_w + half_gap,
            sw - half_w - half_gap,
            &mut y,
            "series_season",
            "Season",
            false,
        );
        self.series_field(c, x, sw, &mut y, "series_dest", "Library root", true);
        self.series_field(c, x, sw, &mut y, "series_ext", "Container", false);
        self.series_field(c, x, sw, &mut y, "series_request", "Request file", true);
        let primary_gap = 12;
        let primary_w = (sw - primary_gap * 2) / 3;
        self.btn(c, x, y + 6, primary_w, 34, "series_load", "Load request", 0);
        self.btn(
            c,
            x + primary_w + primary_gap,
            y + 6,
            primary_w,
            34,
            "series_plan",
            "Plan library",
            1,
        );
        self.btn(
            c,
            x + (primary_w + primary_gap) * 2,
            y + 6,
            sw - (primary_w + primary_gap) * 2,
            34,
            "series_volume",
            "Check volume",
            0,
        );

        // Render every declared action of the shipped series planner widget as
        // an interactive button bound to its command identifier, so no declared
        // action is left unwired or shown as passive text.
        let action_nodes = self.series.planner.declaration().slot_children("actions");
        let actions: Vec<(&str, &str)> = action_nodes
            .iter()
            .filter_map(|node| {
                let command = node.text("command")?;
                let label = node.text("label").unwrap_or(command);
                Some((command, label))
            })
            .collect();
        let actions_top = y + 48;
        if !actions.is_empty() {
            c.txt(x, actions_top, sw, "Planner actions", 13, false, MUTED);
            let gap = 8;
            let count = actions.len() as i32;
            let btn_w = (sw - gap * (count - 1)) / count;
            for (index, (command, label)) in actions.iter().enumerate() {
                let bx = x + index as i32 * (btn_w + gap);
                let bw = if index + 1 == actions.len() {
                    sw - index as i32 * (btn_w + gap)
                } else {
                    btn_w
                };
                self.btn(
                    c,
                    bx,
                    actions_top + 18,
                    bw,
                    32,
                    &format!("series:cmd:{command}"),
                    label,
                    0,
                );
            }
        }
        let note_y = actions_top + 58;
        if !self.series.note.is_empty() && note_y + 20 <= bottom - 4 {
            let note_h = (bottom - 8 - note_y).max(20);
            c.text(
                x,
                note_y,
                sw,
                note_h,
                &self.series.note,
                13,
                false,
                AMBER,
                1,
            );
        }

        // Right column: what the engine planned, as many lines as the panel
        // carries. The two widget surfaces' readouts are held at the foot of
        // the panel so the plan can never push them off it.
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        let plan_x = rx + 24;
        let plan_w = rw - 48;
        c.txt(plan_x, top + 14, plan_w, "Planned library", 15, true, WHITE);

        let mut readouts: Vec<(String, u32)> = self
            .series
            .planner
            .status_lines()
            .into_iter()
            .map(|(field, value)| (format!("Program plan {field}: {value}"), MUTED))
            .collect();
        if let Ok(capacity) = self.series.profiles.capacity_view() {
            readouts.push((
                format!(
                    "Volume: {} free, {} required, {}",
                    capacity.free_bytes,
                    capacity.required_bytes,
                    if capacity.fits { "fits" } else { "short" }
                ),
                if capacity.fits { CYAN } else { AMBER },
            ));
        }

        let mut lines: Vec<(String, bool, u32)> = Vec::new();
        match &self.series.plan {
            None => lines.push((
                "No plan is built. Name a request file or fill the form, then plan the library."
                    .to_owned(),
                false,
                MUTED,
            )),
            Some(plan) => {
                let receipt = if plan.validation.ok {
                    format!("Accepted · {} entries checked", plan.validation.entries)
                } else {
                    format!("{} findings", plan.validation.notes.len())
                };
                lines.push((plan.show_folder.clone(), true, WHITE));
                lines.push((
                    format!("Ordering: {} · {receipt}", plan.ordering.id()),
                    false,
                    if plan.validation.ok { CYAN } else { AMBER },
                ));
                for note in &plan.validation.notes {
                    lines.push((note.clone(), false, AMBER));
                }
                for note in &plan.notes {
                    lines.push((note.clone(), false, MUTED));
                }
                lines.push(("Episodes".to_owned(), true, WHITE));
                for episode in &plan.episodes {
                    lines.push((
                        format!(
                            "S{:02}E{:02}  {} · {} min · {}",
                            episode.season,
                            episode.episode,
                            episode.title,
                            episode.duration_ms / 60_000,
                            episode.file
                        ),
                        false,
                        SOFT,
                    ));
                }
                lines.push(("Discs".to_owned(), true, WHITE));
                for disc in &plan.discs {
                    let runtime: u128 = disc
                        .episodes
                        .iter()
                        .map(|episode| u128::from(episode.duration_ms))
                        .sum();
                    lines.push((
                        format!(
                            "{} · {} episodes · {} min · {} set aside",
                            disc.label,
                            disc.episodes.len(),
                            runtime / 60_000,
                            disc.excluded.len() + disc.duplicates.len()
                        ),
                        false,
                        SOFT,
                    ));
                }
                if !plan.hints.is_empty() {
                    lines.push(("Boundary hints".to_owned(), true, WHITE));
                    for hint in &plan.hints {
                        lines.push((
                            format!(
                                "{} · segment {} · {} ms over {} episodes agreeing ({}-{} ms)",
                                hint.kind.id(),
                                hint.segment,
                                hint.length_ms,
                                hint.agreement,
                                hint.min_ms,
                                hint.max_ms
                            ),
                            false,
                            SOFT,
                        ));
                    }
                }
                if let Some(report) = self.series.planner.report() {
                    lines.push(("Plan report".to_owned(), true, WHITE));
                    for report_line in report.lines() {
                        lines.push((report_line.to_owned(), false, SOFT));
                    }
                }
            }
        }

        // One row is held back for the marker that says how many plan lines
        // did not fit in the fixed-height panel, so the marker never lands on
        // the readouts.
        let reserve = readouts.len() as i32 * 22;
        let floor = top + ph - 12 - reserve;
        let available_rows = usize::try_from((floor - (top + 44)) / 22).unwrap_or(0);
        let (shown, overflow) = if lines.len() <= available_rows {
            (lines.len(), 0)
        } else if available_rows > 0 {
            let shown = available_rows - 1;
            (shown, lines.len() - shown)
        } else {
            (0, 0)
        };
        for (index, (line, bold, colour)) in lines.iter().take(shown).enumerate() {
            c.txt(
                plan_x,
                top + 44 + index as i32 * 22,
                plan_w,
                line,
                14,
                *bold,
                *colour,
            );
        }
        if overflow > 0 {
            c.txt(
                plan_x,
                top + 44 + shown as i32 * 22,
                plan_w,
                &format!("… {overflow} more lines"),
                13,
                false,
                MUTED,
            );
        }
        for (index, (line, colour)) in readouts.iter().enumerate() {
            c.txt(
                plan_x,
                floor + index as i32 * 22,
                plan_w,
                line,
                13,
                false,
                *colour,
            );
        }
    }

    /// Draw one labelled text field of the series request, its browse button
    /// when the field names a path, and advance the y the next control starts
    /// at. The field and its browse button are siblings that never overlap.
    fn series_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        w: i32,
        y: &mut i32,
        key: &str,
        label: &str,
        browsable: bool,
    ) {
        c.txt(x, *y, w, label, 13, false, MUTED);
        let field_w = if browsable { w - 46 } else { w };
        let hot = self.hit(c, x, *y + 16, field_w, 28, &format!("series:edit:{key}"));
        let focused = self.series.editing == key;
        c.panel(
            x,
            *y + 16,
            field_w,
            28,
            8,
            FIELD,
            if hot || focused { CYAN } else { LINE },
        );
        let shown = self
            .series
            .field_mut(key)
            .filter(|value| !value.is_empty())
            .cloned()
            .unwrap_or_else(|| label.to_owned());
        c.txt(
            x + 10,
            *y + 23,
            field_w - 20,
            &shown,
            14,
            false,
            if shown == label { MUTED } else { WHITE },
        );
        if browsable {
            self.btn(
                c,
                x + w - 42,
                *y + 16,
                42,
                28,
                &format!("{key}_browse"),
                "@folder",
                0,
            );
        }
        *y += 50;
    }

    /// Open a native file or folder picker for the Series Planner page.
    fn series_pick(&mut self, folder: bool, title: &str) -> Option<PathBuf> {
        #[cfg(test)]
        if let Some(picker) = self.test_series_picker.as_mut() {
            return picker(folder, title);
        }
        pick(self.win, folder, title)
    }

    /// Choose the library root folder via the native folder picker.
    fn run_series_browse_dest(&mut self) {
        if let Some(path) = self.series_pick(true, "Choose the library root folder") {
            self.series.destination = path.to_string_lossy().into_owned();
            self.series.editing = "series_dest".to_owned();
            self.series.note = format!("Library root: {}", self.series.destination);
        }
    }

    /// Choose a series request JSON file via the native file picker and load
    /// its fields into the form.
    fn run_series_browse_request(&mut self) {
        if let Some(path) = self.series_pick(false, "Choose a series request JSON file") {
            self.series.request_file = path.to_string_lossy().into_owned();
            self.series.editing = "series_request".to_owned();
            self.run_series_load();
        }
    }

    /// Plan the library the series request describes and synchronize the
    /// shipped `SeriesPlannerSurface` so the page's status readout and
    /// declared planner actions operate on the live plan.
    fn run_series_plan(&mut self) {
        match self.series.request() {
            Err(error) => self.series.note = error,
            Ok(request) => match crate::series_planner::plan(&request) {
                Ok(plan) => {
                    // Populate the widget surface from the authoritative plan
                    // and clear any stale delivery capacity check.
                    let mut surface = crate::series_widgets::SeriesPlannerSurface::new();
                    if let Err(error) = surface.load_library_plan(&plan) {
                        self.series.note = error;
                    } else {
                        self.series.note = String::new();
                    }
                    self.series.planner = surface;
                    self.series.profiles = crate::series_widgets::DeliveryProfilesSurface::new();
                    self.series.plan = Some(plan);
                }
                Err(error) => {
                    self.series.planner = crate::series_widgets::SeriesPlannerSurface::new();
                    self.series.profiles = crate::series_widgets::DeliveryProfilesSurface::new();
                    self.series.plan = None;
                    self.series.note = error;
                }
            },
        }
    }

    /// Execute one declared action of the shipped `SeriesPlannerSurface` widget
    /// (`build_plan`, `suggest_names`, `set_identity`, `report`).
    fn run_series_command(&mut self, command: &str) {
        match command {
            "build_plan" => {
                self.run_series_plan();
                if let Some(plan) = self.series.plan.as_ref() {
                    self.series.note = format!(
                        "Planned {} episode(s) for {}.",
                        plan.episodes.len(),
                        plan.show_folder
                    );
                }
            }
            "set_identity" => {
                let current = self.series.planner.plan_view().ok();
                let season = if !self.series.season.trim().is_empty() {
                    self.series.season.trim().to_owned()
                } else {
                    current
                        .as_ref()
                        .map(|view| view.season.clone())
                        .unwrap_or_else(|| "1".to_owned())
                };
                let first = current
                    .as_ref()
                    .map(|view| view.first.clone())
                    .unwrap_or_else(|| "1".to_owned());
                let disc = current.as_ref().and_then(|view| view.disc);
                let args = serde_json::json!({
                    "season": season,
                    "first": first,
                    "disc": disc,
                })
                .to_string();
                match self.series.planner.run("set_identity", Some(&args)) {
                    Ok(message) => {
                        if let Ok(parsed_season) = season.parse::<i32>() {
                            if let Some(plan) = self.series.plan.as_mut() {
                                if let Err(error) =
                                    crate::series_planner::reapply_season(plan, parsed_season)
                                {
                                    self.series.note = error;
                                    return;
                                }
                                let _ = self.series.planner.load_library_plan(plan);
                                self.series.profiles =
                                    crate::series_widgets::DeliveryProfilesSurface::new();
                            }
                        }
                        self.series.season = season;
                        self.series.note = message;
                    }
                    Err(error) => self.series.note = error,
                }
            }
            "suggest_names" => match self.series.planner.run("suggest_names", None) {
                Ok(message) => {
                    if let Ok(view) = self.series.planner.plan_view() {
                        if !view.show.trim().is_empty() {
                            self.series.show = view.show;
                        }
                    }
                    self.series.note = message;
                }
                Err(error) => self.series.note = error,
            },
            "report" => match self.series.planner.run("report", None) {
                Ok(_) => self.series.note = "Plan report rendered.".to_owned(),
                Err(error) => self.series.note = error,
            },
            other => match self.series.planner.run(other, None) {
                Ok(message) => self.series.note = message,
                Err(error) => self.series.note = error,
            },
        }
    }

    /// Adopt the facts the request file carries into the form, so the operator
    /// reads back what the next plan will be built from.
    fn run_series_load(&mut self) {
        match self.series.request() {
            Err(error) => self.series.note = error,
            Ok(request) => {
                self.series.show = request.show.clone();
                self.series.year = request
                    .year
                    .map(|year| year.to_string())
                    .unwrap_or_default();
                self.series.season = request
                    .season
                    .map(|season| season.to_string())
                    .unwrap_or_default();
                self.series.destination = request.destination.clone();
                self.series.extension = request.extension.clone();
                self.series.note = format!(
                    "Loaded {} disc(s) for {}.",
                    request.discs.len(),
                    request.show
                );
            }
        }
    }

    /// Price the planned box set with the first published delivery profile and
    /// check it against the volume the library root names.
    fn run_series_volume(&mut self) {
        let plan = match self.series.plan.clone() {
            Some(plan) => plan,
            None => {
                self.series.note = "Plan the library before checking the volume.".to_owned();
                return;
            }
        };
        let seconds = plan
            .episodes
            .iter()
            .map(|episode| episode.duration_ms as f64 / 1000.0)
            .sum::<f64>();
        let profile = match self.series.profiles.catalog() {
            Err(error) => {
                self.series.note = error;
                return;
            }
            Ok(catalog) => match catalog.first() {
                Some(row) => row.clone(),
                None => {
                    self.series.note = "No delivery profile is published.".to_owned();
                    return;
                }
            },
        };
        // Pass 0 for source_channels: per delivery_profiles::PlaybackProfile::select,
        // zero denotes an unprobed soundtrack so the delivery engine selects its own
        // audio layout without the UI inventing a fixed channel count.
        let estimate = match self.series.profiles.estimate_delivery(
            &profile.id,
            profile.width,
            profile.height,
            seconds,
            0,
        ) {
            Err(error) => {
                self.series.note = error;
                return;
            }
            Ok(view) => view,
        };
        let root = if self.series.destination.trim().is_empty() {
            plan.destination.clone()
        } else {
            self.series.destination.trim().to_owned()
        };
        if root.is_empty() {
            self.series.note = format!(
                "The box set is estimated at {} bytes; name a library root to check the volume.",
                estimate.total_bytes
            );
            return;
        }
        let free = match crate::delivery_profiles::free_space(std::path::Path::new(&root)) {
            Err(error) => {
                self.series.note = error;
                return;
            }
            Ok(free) => free,
        };
        // Read the operator's configured destination volume reserve from the
        // settings registry rather than applying a hardcoded reserve constant.
        let reserve_bytes = self
            .studio_settings
            .get_int("network_delivery.reserve_bytes")
            .ok()
            .and_then(|value| u64::try_from(value).ok())
            .unwrap_or(0);
        match self
            .series
            .profiles
            .check_space(estimate.total_bytes, free, reserve_bytes)
        {
            Err(error) => self.series.note = error,
            Ok(view) => {
                self.series.note = if view.fits {
                    format!(
                        "The {} box set fits the volume with {} bytes to spare.",
                        estimate.profile,
                        free.saturating_sub(view.required_bytes)
                    )
                } else {
                    format!(
                        "The {} box set is short by {} bytes.",
                        estimate.profile, view.shortfall_bytes
                    )
                }
            }
        }
    }
}
