use crate::library::{Plan as MovePlan, Settings as Shelves};
use serde_json::Value as DiscPlan;

fn split_path_segments(token: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    for ch in token.chars() {
        cur.push(ch);
        if ch == '/' || ch == '\\' {
            parts.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

fn wrap_catalog_column(text: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(12);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return vec![String::new()];
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in trimmed.split_whitespace() {
        let word_len = word.chars().count();
        let cur_len = current.chars().count();
        if word_len <= max_chars {
            if cur_len > 0 && cur_len + 1 + word_len > max_chars {
                lines.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
            continue;
        }
        if !current.is_empty() {
            lines.push(std::mem::take(&mut current));
        }
        let mut path_line = String::new();
        for seg in split_path_segments(word) {
            let seg_len = seg.chars().count();
            let pl_len = path_line.chars().count();
            if seg_len <= max_chars {
                if pl_len > 0 && pl_len + seg_len > max_chars {
                    lines.push(std::mem::take(&mut path_line));
                }
                path_line.push_str(&seg);
            } else {
                if !path_line.is_empty() {
                    lines.push(std::mem::take(&mut path_line));
                }
                let chars: Vec<char> = seg.chars().collect();
                for chunk in chars.chunks(max_chars) {
                    lines.push(chunk.iter().collect());
                }
            }
        }
        current = path_line;
    }
    if !current.is_empty() {
        lines.push(current);
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

fn wrap_catalog_rows(
    rows_text: &[(String, String, bool)],
    span: i32,
) -> Vec<(String, String, bool)> {
    let left_max = ((span / 2 - 24) / 9).max(16) as usize;
    let right_max = ((span / 2 - 16) / 8).max(18) as usize;
    let mut wrapped = Vec::new();
    for (left_t, right_t, flagged) in rows_text {
        let left_lines = wrap_catalog_column(left_t, left_max);
        let right_lines = wrap_catalog_column(right_t, right_max);
        let count = left_lines.len().max(right_lines.len()).max(1);
        for line_idx in 0..count {
            wrapped.push((
                left_lines.get(line_idx).cloned().unwrap_or_default(),
                right_lines.get(line_idx).cloned().unwrap_or_default(),
                *flagged,
            ));
        }
    }
    wrapped
}

#[derive(Default)]
struct Librarian {
    settings: Option<Shelves>,
    plan: MovePlan,
    disc: DiscPlan,
    field: String,
    pos: usize,
    rows: usize,
    note: String,
    waiting: Option<Receiver<R<(MovePlan, String)>>>,
    queen: Option<Receiver<R<DiscPlan>>>,
    confirm: bool,
    seasons: Option<Vec<crate::library::SeasonRow>>,
    catalog_view: bool,
    formats_view: bool,
    library_view: bool,
    extensions_draft: String,
    probe_content: bool,
    catalog_json: DiscPlan,
    library_json: DiscPlan,
}
impl App {
    fn poll_library(&mut self) -> bool {
        let mut change = false;
        if let Some(rx) = &self.lib.waiting {
            match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => (),
                r => {
                    self.lib.waiting = None;
                    match r.unwrap_or_else(|_| Err("Library worker stopped.".into())) {
                        Ok((plan, note)) => {
                            self.lib.plan = plan;
                            self.lib.note = note;
                            self.lib.pos = 0;
                        }
                        Err(e) => self.lib.note = e,
                    }
                    change = true;
                }
            }
        }
        if let Some(rx) = &self.lib.queen {
            match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => (),
                r => {
                    self.lib.queen = None;
                    match r.unwrap_or_else(|_| Err("The AI review stopped.".into())) {
                        Ok(d) => {
                            self.lib.disc = d;
                            self.lib.note = "Check the AI suggestions before starting.".into()
                        }
                        Err(e) => self.lib.note = e,
                    }
                    change = true;
                }
            }
        }
        change
    }
    fn library_worker(&mut self, mode: &str) -> R<()> {
        if self.lib.waiting.is_some() {
            return Err("Library is busy".into());
        }
        let s = self
            .lib
            .settings
            .clone()
            .ok_or("Choose a movie folder first")?;
        if s.movies != PathBuf::from(&self.cfg.dest) {
            return Err("Reopen Library after changing the movie folder".into());
        }
        let mode = mode.to_owned();
        let mut old = MovePlan::default();
        if mode == "apply" {
            std::mem::swap(&mut self.lib.plan, &mut old);
        }
        let (tx, rx) = mpsc::channel();
        self.lib.waiting = Some(rx);
        self.lib.note = match mode.as_str() {
            "queen" => "The configured AI is checking title names…",
            "apply" | "undo" => "Updating files and move history…",
            _ => "Checking video files…",
        }
        .into();
        thread::spawn(move || {
            let result = (|| {
                let message = match mode.as_str() {
                    "apply" => format!(
                        "Moved {} files. Undo is available.",
                        crate::library::apply(&s, &old)?
                    ),
                    "undo" => format!("Restored {} files.", crate::library::undo(&s)?),
                    "queen" => {
                        "AI suggestions start unchecked. Select the groups you want.".into()
                    }
                    _ => "Review the proposed moves below. Files are never replaced.".into(),
                };
                Ok((crate::library::scan(&s, None, mode == "queen")?, message))
            })();
            let _ = tx.send(result);
        });
        Ok(())
    }
    fn batch_text(&mut self, text: &str) {
        if self.lib.field.is_empty() || self.lib.queen.is_some() {
            return;
        }
        let key = &self.lib.field;
        let d = &mut self.lib.disc;
        let dest = if let Some((k, i)) = key.split_once(':') {
            &mut d["items"][i.parse::<usize>().unwrap()][k]
        } else {
            &mut d[key.as_str()]
        };
        let mut value = dest.as_str().unwrap_or("").to_string();
        if self.all {
            value.clear();
            self.all = false
        }
        for ch in text.chars() {
            if ch == '\u{8}' {
                value.pop();
            } else if !ch.is_control() && value.len() < 640 {
                value.push(ch)
            }
        }
        *dest = value.into()
    }
    fn batch_editor(&mut self, plan: DiscPlan) {
        self.lib.seasons = None;
        self.lib.disc = plan;
        self.lib.pos = 0;
        self.lib.queen = None;
        self.lib.note = "Select the programs to keep. Check the order before starting.".into();
        self.lib.field.clear();
        self.all = false;
        self.page = Page::Batch;
    }
    /// Resolves the movie folder for the local media library catalog from
    /// active config, organizer shelves, or `disc.movie_folder` in `studio.json`.
    fn library_catalog_root(&self) -> Option<PathBuf> {
        let candidates = [
            Some(self.cfg.dest.trim().to_owned()),
            self.lib
                .settings
                .as_ref()
                .map(|s| s.movies.display().to_string()),
            crate::engine_cli::runtime_settings()
                .ok()
                .and_then(|s| s.get_text("disc.movie_folder").ok()),
            self.studio_settings.get_text("disc.movie_folder").ok(),
        ];
        for candidate in candidates.into_iter().flatten() {
            let trimmed = candidate.trim();
            if !trimmed.is_empty() {
                let path = PathBuf::from(trimmed);
                if path.is_dir() {
                    return Some(path);
                }
            }
        }
        None
    }
    /// Runs one local media library catalog operation through the product's
    /// own command path, so the interface, the command line and the request
    /// surface all take the same route into the catalog.
    fn library_operation(&mut self, input: DiscPlan) -> R<()> {
        self.lib.library_json =
            crate::engine_cli::gui_operation("library_catalog", &input.to_string())?;
        Ok(())
    }
    /// The destination folder the save action writes into, when the field
    /// holds a folder name.
    fn library_destination(&self) -> Option<String> {
        self.lib
            .disc
            .get("library-dest")?
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    }
    /// Saves every file the catalog holds into the destination folder. Each
    /// copy is staged, verified and committed through the save journal, and
    /// a copy that fails is counted rather than hidden.
    fn library_save_all(&mut self, destination: &str) -> R<(usize, usize)> {
        if self.lib.library_json["titles"].as_array().is_none() {
            let _ = self.library_operation(serde_json::json!({ "action": "report" }));
        }
        let titles = self
            .lib
            .library_json["titles"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        let mut saved = 0;
        let mut failed = 0;
        for title in &titles {
            for file in title["files"].as_array().cloned().unwrap_or_default() {
                let Some(source) = file["path"].as_str() else {
                    continue;
                };
                let input = serde_json::json!({
                    "action": "save",
                    "source": source,
                    "destination": destination,
                });
                match crate::engine_cli::gui_operation("library_catalog", &input.to_string()) {
                    Ok(result) => {
                        saved += 1;
                        self.lib.library_json = result;
                    }
                    Err(_) => failed += 1,
                }
            }
        }
        self.library_operation(serde_json::json!({ "action": "status" }))?;
        Ok((saved, failed))
    }
    /// Recovers every save job the journal of the catalog directory holds.
    fn library_recover(&mut self) -> R<usize> {
        let result = crate::engine_cli::gui_operation(
            "library_catalog",
            &serde_json::json!({ "action": "recover" }).to_string(),
        )?;
        let recovered = result["jobs"].as_array().map_or(0, Vec::len);
        self.lib.library_json = result;
        Ok(recovered)
    }
    fn library_action(&mut self, k: &str) -> R<()> {
        if k == "open" {
            if self.cfg != self.edit {
                return Err("Apply your movie folder first.".into());
            }
            if self.cfg.dest.trim().is_empty() {
                if let Some(folder) = crate::engine_cli::runtime_settings()
                    .ok()
                    .and_then(|s| s.get_text("disc.movie_folder").ok())
                    .or_else(|| self.studio_settings.get_text("disc.movie_folder").ok())
                {
                    let trimmed = folder.trim();
                    if !trimmed.is_empty() {
                        self.cfg.dest = trimmed.to_owned();
                        self.edit.dest = trimmed.to_owned();
                    }
                }
            }
            self.page = Page::Library;
            if self.lib.waiting.is_some() {
                return Ok(());
            }
            self.lib = Librarian {
                settings: Some(Shelves::load(std::path::Path::new(&self.cfg.dest))),
                ..Default::default()
            };
            return self.library_worker("scan");
        }
        if k == "library" || k.starts_with("library-") {
            match k {
                "library-back" => {
                    self.lib.library_view = false;
                    self.lib.field.clear();
                    self.lib.pos = 0;
                    self.lib.note.clear();
                }
                "library" | "library-refresh" => {
                    self.lib.library_view = true;
                    self.lib.catalog_view = false;
                    self.lib.formats_view = false;
                    self.lib.seasons = None;
                    self.lib.pos = 0;
                    if let Some(root) = self.library_catalog_root() {
                        let root_str = root.display().to_string();
                        let dest_empty = self
                            .lib
                            .disc
                            .get("library-dest")
                            .and_then(|v| v.as_str())
                            .is_none_or(|text| text.trim().is_empty());
                        if dest_empty {
                            self.lib.disc["library-dest"] = root_str.clone().into();
                        }
                        // The interface refresh catalogs names, sizes and fingerprints only.
                        // Hashing every byte of a large network library on the window
                        // thread froze the app for the whole transfer.
                        self.library_operation(serde_json::json!({
                            "action": "scan",
                            "root": root_str,
                            "digest": false,
                        }))?;
                        let catalog = &self.lib.library_json["catalog"];
                        let missing = catalog["missing"].as_u64().unwrap_or(0);
                        self.lib.note = if missing > 0 {
                            format!(
                                "Catalogued {} file(s): {} movie(s), {} episode(s), {} missing.",
                                catalog["entries"].as_u64().unwrap_or(0),
                                catalog["movies"].as_u64().unwrap_or(0),
                                catalog["episodes"].as_u64().unwrap_or(0),
                                missing
                            )
                        } else {
                            format!(
                                "Catalogued {} file(s): {} movie(s), {} episode(s).",
                                catalog["entries"].as_u64().unwrap_or(0),
                                catalog["movies"].as_u64().unwrap_or(0),
                                catalog["episodes"].as_u64().unwrap_or(0)
                            )
                        };
                    } else {
                        self.library_operation(serde_json::json!({ "action": "report" }))?;
                        let catalog = &self.lib.library_json["catalog"];
                        let entries = catalog["entries"].as_u64().unwrap_or(0);
                        let missing = catalog["missing"].as_u64().unwrap_or(0);
                        self.lib.note = if entries > 0 || missing > 0 {
                            format!(
                                "Loaded {} saved file(s) ({} missing). Connect a movie folder to rescan.",
                                entries, missing
                            )
                        } else {
                            "Library catalog open. Connect a movie folder or scan from Operations."
                                .into()
                        };
                    }
                }
                "library-save" => {
                    let destination = self
                        .library_destination()
                        .ok_or("Name a destination folder first.")?;
                    let (saved, failed) = self.library_save_all(&destination)?;
                    self.lib.note = if failed == 0 {
                        format!("Saved {saved} file(s) to {destination}.")
                    } else {
                        format!(
                            "Saved {saved} file(s); {failed} failed. The journal holds every job."
                        )
                    };
                }
                "library-recover" => {
                    let recovered = self.library_recover()?;
                    self.lib.note = format!(
                        "Recovered {recovered} save job(s) from the journal."
                    );
                }
                _ => {}
            }
            return Ok(());
        }
        if self.lib.library_view && matches!(k, "edit:library-dest" | "prev" | "next") {
            match k {
                "edit:library-dest" => {
                    self.lib.field = "library-dest".into();
                    self.all = true;
                }
                "next" => self.lib.pos += self.lib.rows,
                "prev" => self.lib.pos = self.lib.pos.saturating_sub(self.lib.rows),
                _ => {}
            }
            return Ok(());
        }
        if self.lib.waiting.is_some() || self.lib.queen.is_some() {
            return Err("Check in progress.".into());
        }
        if k == "catalog" || k.starts_with("catalog-") {
            let s = self
                .lib
                .settings
                .clone()
                .ok_or("Choose a movie folder first")?;
            match k {
                "catalog-back" => {
                    self.lib.catalog_view = false;
                    self.lib.pos = 0;
                    self.lib.note.clear();
                }
                "catalog" | "catalog-scan" => {
                    self.lib.catalog_view = true;
                    self.lib.formats_view = false;
                    self.lib.seasons = None;
                    self.lib.pos = 0;
                    let result =
                        crate::library::organizer_catalog_scan(&s.movies, None, None, None)?;
                    self.lib.note = format!(
                        "Catalogued {} file(s), {} duplicate group(s).",
                        result["catalog_entries"].as_u64().unwrap_or(0),
                        result["duplicate_groups"].as_array().map_or(0, Vec::len)
                    );
                    self.lib.catalog_json = result;
                }
                "catalog-organize" => {
                    let result =
                        crate::library::organizer_organize_dir(&s.movies, None, None, None, false)?;
                    self.lib.note = format!(
                        "Scanned {} file(s); {} canonical rename(s) suggested.",
                        result["scanned"].as_u64().unwrap_or(0),
                        result["proposed_renames"].as_array().map_or(0, Vec::len)
                    );
                    self.lib.catalog_json = result;
                }
                "catalog-apply" => {
                    let result =
                        crate::library::organizer_organize_dir(&s.movies, None, None, None, true)?;
                    self.lib.note = format!(
                        "Applied {} canonical rename(s) across {} scanned file(s).",
                        result["renamed"].as_array().map_or(0, Vec::len),
                        result["scanned"].as_u64().unwrap_or(0)
                    );
                    self.lib.catalog_json = result;
                }
                "catalog-undo" => {
                    let undone = crate::library::organizer_undo_dir(&s.movies, None)?;
                    let refreshed =
                        crate::library::organizer_catalog_scan(&s.movies, None, None, None)?;
                    self.lib.note = format!(
                        "Undid {} organizer rename(s).",
                        undone["restored_count"].as_u64().unwrap_or(0)
                    );
                    self.lib.catalog_json = refreshed;
                }
                "catalog-ingest" => {
                    let result = crate::library::organizer_ingest_check(
                        &s.movies,
                        None,
                        None,
                        None,
                        None,
                        Some(0),
                    )?;
                    self.lib.note = format!(
                        "Ingest check: {} held, {} enqueued.",
                        result["held"].as_array().map_or(0, Vec::len),
                        result["enqueued"].as_array().map_or(0, Vec::len)
                    );
                }
                _ => {}
            }
            return Ok(());
        }
        if k == "formats" || k.starts_with("formats-") || k == "toggle-probe" {
            match k {
                "formats-back" => {
                    self.lib.formats_view = false;
                    self.lib.field.clear();
                    self.lib.note.clear();
                }
                "formats" => {
                    self.lib.formats_view = true;
                    self.lib.catalog_view = false;
                    self.lib.seasons = None;
                    self.lib.extensions_draft = crate::library::configured_extensions().join(",");
                    self.lib.probe_content = crate::library::configured_probe_content();
                    self.lib.note =
                        "Edit recognized media extensions (comma-separated) and press Save formats."
                            .into();
                }
                "toggle-probe" => {
                    self.lib.probe_content = !self.lib.probe_content;
                }
                "formats-default" => {
                    self.lib.extensions_draft = crate::media_organizer::default_extensions_csv();
                    self.lib.probe_content = true;
                    self.lib.note = "Restored unified format list. Press Save formats to persist."
                        .into();
                }
                "formats-save" => {
                    let parsed =
                        crate::media_organizer::parse_extensions(&self.lib.extensions_draft);
                    if parsed.is_empty() {
                        return Err("Enter at least one media extension.".into());
                    }
                    let joined = parsed.join(",");
                    crate::engine_cli::settings_command(&[
                        "--settings-set".to_owned(),
                        format!("organizer.extensions={joined}"),
                    ])?;
                    crate::engine_cli::settings_command(&[
                        "--settings-set".to_owned(),
                        format!("organizer.probe_content={}", self.lib.probe_content),
                    ])?;
                    self.lib.extensions_draft = joined;
                    self.lib.formats_view = false;
                    self.lib.field.clear();
                    self.lib.note = format!("Saved {} media extension(s).", parsed.len());
                    if self.lib.settings.is_some() && !self.cfg.dest.is_empty() {
                        self.library_worker("scan")?;
                    }
                }
                _ => {}
            }
            return Ok(());
        }
        if k == "seasons" || k.starts_with("season-") {
            let s = Shelves::load(std::path::Path::new(&self.cfg.dest));
            if k == "season-back" {
                self.lib.seasons = None;
                self.lib.pos = 0;
                self.lib.note.clear();
                return Ok(());
            }
            if k == "seasons" {
                self.lib.pos = 0;
            } else {
                let (what, index) = k.split_once(':').ok_or("Choose season")?;
                let r = self
                    .lib
                    .seasons
                    .as_ref()
                    .and_then(|v| v.get(index.parse::<usize>().ok()?))
                    .ok_or("Refresh seasons")?;
                if what == "season-use" || what == "season-new" {
                    let new = what == "season-new";
                    if self.page != Page::Batch
                        || r.finished
                        || (!new && (r.ended || r.next == 0))
                        || (new && r.number >= 99)
                    {
                        return Err("Reopen or check this season first".into());
                    }
                    let d = &mut self.lib.disc;
                    d["tv"] = true.into();
                    d["show"] = r.name.clone().into();
                    d["season"] = (r.number + u64::from(new)).to_string().into();
                    d["first"] = if new {
                        "1".into()
                    } else {
                        r.next.to_string().into()
                    };
                    self.lib.note =
                        "Check the episode order and first number, then choose Start selected."
                            .into();
                    self.lib.seasons = None;
                    self.lib.pos = 0;
                    return Ok(());
                }
                if self.jobs.iter().any(Job::active) {
                    return Err("Wait for the current disc to finish".into());
                }
                s.toggle_end(r, what == "season-series")?;
            }
            self.lib.seasons = Some(s.seasons()?);
            self.lib.note.clear();
            return Ok(());
        }
        let confirmed = self.lib.confirm;
        self.lib.confirm = false;
        let selected = self.index();
        self.lib.field.clear();
        let d = &mut self.lib.disc;
        match k {
            "next" => self.lib.pos += self.lib.rows,
            "prev" => self.lib.pos = self.lib.pos.saturating_sub(self.lib.rows),
            "scan" | "queen" | "apply" => self.library_worker(k)?,
            "undo" if !confirmed => {
                self.lib.confirm = true;
                self.lib.note = "Click Confirm undo to reverse the last group of moves.".into()
            }
            "undo" => self.library_worker(k)?,
            "tv" | "group" | "review" => {
                let mut s = self.lib.settings.clone().ok_or("Select a movie folder")?;
                match k {
                    "tv" => {
                        if let Some(p) = pick(self.win, true, "Choose the TV Shows folder") {
                            s.tv = p
                        } else {
                            return Ok(());
                        }
                    }
                    "group" => s.group = !s.group,
                    _ => s.review = !s.review,
                }
                s.persist()?;
                self.lib.settings = Some(s);
                self.library_worker("scan")?
            }
            "import" => {
                let i = selected.ok_or("Choose the disc")?;
                if !self.cfg.queen || self.cfg != self.edit {
                    return Err("Choose the AI DVD mode and apply your settings first.".into());
                }
                self.jobs[i].approve_plan(d, &self.cfg)?;
                self.title = clean(&self.jobs[i].title());
                if self.title.is_empty() {
                    self.title = "DVD programs".into()
                }
                self.jobs[i].manual = Arc::new(AtomicBool::new(false));
                self.action("retry")?;
            }
            "suggest" => {
                let (tx, rx) = mpsc::channel();
                self.lib.queen = Some(rx);
                self.lib.note = "The configured AI is checking the disc label and runtimes…".into();
                let mut copy = d.clone();
                thread::spawn(move || {
                    let _ = tx.send(crate::series::suggest(&mut copy).map(|_| copy));
                });
            }
            "shows" | "movies" => d["tv"] = (k == "shows").into(),
            _ if k.starts_with("move:") => {
                let idx = k[5..].parse::<usize>().unwrap();
                let target = self.lib.plan.changes[idx].to.parent().map(PathBuf::from);
                let enable = !self.lib.plan.changes[idx].enabled;
                for row in &mut self.lib.plan.changes {
                    if row.to.parent() == target.as_deref() {
                        row.enabled = enable
                    }
                }
            }
            _ if k.starts_with("edit:") => {
                self.lib.field = k[5..].into();
                self.all = true
            }
            _ if k.contains(':') => {
                let (action, index) = k.split_once(':').unwrap();
                let i = index.parse::<usize>().unwrap();
                let a = d["items"].as_array_mut().ok_or("No items")?;
                match action {
                    "use" => a[i]["enabled"] = (a[i]["enabled"] != true).into(),
                    "up" if i > 0 => {
                        a.swap(i - 1, i);
                        if i == self.lib.pos {
                            self.lib.pos -= 1
                        }
                    }
                    "down" if i + 1 < a.len() => {
                        a.swap(i, i + 1);
                        if i + 1 == self.lib.pos + self.lib.rows {
                            self.lib.pos += 1
                        }
                    }
                    _ => (),
                }
            }
            _ => (),
        }
        Ok(())
    }
    fn disc_field(
        &mut self,
        c: &mut Canvas,
        x: i32,
        y: i32,
        w: i32,
        key: &str,
        text: &str,
        hint: &str,
    ) {
        let focused = self.lib.field == key;
        let hover = self.hit(c, x, y, w, 34, &format!("lib:edit:{key}"));
        c.panel(
            x,
            y,
            w,
            34,
            7,
            if focused && self.all { 0x194255 } else { FIELD },
            if focused || hover { CYAN } else { LINE },
        );
        let mut value = if text.is_empty() { hint } else { text }.to_owned();
        if focused && !self.all {
            value.push('|');
            let len = (w / 8 - 2).max(2) as usize;
            value = value
                .chars()
                .skip(value.chars().count().saturating_sub(len))
                .collect()
        }
        c.txt(
            x + 8,
            y + 5,
            w - 14,
            &value,
            14,
            false,
            if text.is_empty() { MUTED } else { WHITE },
        );
    }
    fn library_panel(&mut self, c: &mut Canvas, w: i32, h: i32) {
        let sw = (w - 44).min(960);
        let sh = (h - 36).min(770);
        let l = (w - sw) / 2;
        let t = (h - sh) / 2;
        let x = l + 26;
        let span = sw - 52;
        let right = x + span;
        let bottom = t + sh;
        let batch = self.page == Page::Batch;
        if self.lib.formats_view {
            let fmt_decl = crate::dazzle_catalog_widgets::library_formats_widget();
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 120,
                fmt_decl.root_title("Media organizer formats"),
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 96, t + 17, 96, 34, "lib:formats-back", "Back", 0);
            c.txt(
                x,
                t + 64,
                span,
                "Configure recognized extensions across modern and legacy video and audio containers.",
                14,
                false,
                SOFT,
            );
            c.txt(x, t + 100, span, "Recognized extensions (comma-separated)", 14, true, WHITE);
            let ext_text = self.lib.extensions_draft.clone();
            self.disc_field(
                c,
                x,
                t + 126,
                span,
                "extensions",
                &ext_text,
                "mp4,mkv,mov,dv,vob,ifo,bup,flac,wav",
            );
            self.btn(
                c,
                x,
                t + 178,
                270,
                36,
                "lib:toggle-probe",
                if self.lib.probe_content {
                    "Content signature probe  ·  On"
                } else {
                    "Content signature probe  ·  Off"
                },
                if self.lib.probe_content { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 284,
                t + 178,
                220,
                36,
                "lib:formats-default",
                fmt_decl.action_label("formats_reset_defaults", "Reset unified defaults"),
                0,
            );
            self.btn(
                c,
                right - 160,
                t + 178,
                160,
                36,
                "lib:formats-save",
                fmt_decl.action_label("formats_save", "Save formats"),
                1,
            );
            let count = crate::media_organizer::parse_extensions(&ext_text).len();
            c.txt(
                x,
                t + 234,
                span,
                &format!(
                    "{count} extension(s) configured. Signature probing also detects DVD IFO/BUP and raw DV streams."
                ),
                14,
                false,
                SOFT,
            );
            c.txt(x, bottom - 50, span, &self.lib.note, 14, false, AMBER);
            return;
        }
        if self.lib.library_view {
            let lib_decl = crate::dazzle_catalog_widgets::library_catalog();
            let catalog_dir = crate::engine_cli::library_catalog_config().catalog_dir;
            let catalog = crate::library_catalog::Catalog::open(&catalog_dir)
                .unwrap_or_else(|_| crate::library_catalog::Catalog::empty(&catalog_dir));
            let library_view = crate::dazzle_catalog_widgets::library_view(&catalog);
            let journal_scan = catalog.scan_journal();
            let library_error = match (&library_view, &journal_scan) {
                (Ok(_), Ok(_)) => String::new(),
                (Err(error), _) | (_, Err(error)) => error.clone(),
            };
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 120,
                lib_decl.root_title("Library"),
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 96, t + 17, 96, 34, "lib:library-back", "Back", 0);
            let actions = crate::dazzle_catalog_widgets::library_actions();
            self.btn(
                c,
                x,
                t + 64,
                146,
                34,
                "lib:library-refresh",
                lib_decl.action_label(actions[0], "Refresh catalog"),
                1,
            );
            self.btn(
                c,
                x + 156,
                t + 64,
                176,
                34,
                "lib:library-save",
                lib_decl.action_label(actions[1], "Save to destination"),
                0,
            );
            self.btn(
                c,
                x + 342,
                t + 64,
                140,
                34,
                "lib:library-recover",
                lib_decl.action_label(actions[2], "Recover saves"),
                0,
            );
            let destination = self
                .lib
                .disc
                .get("library-dest")
                .and_then(|value| value.as_str())
                .unwrap_or("")
                .to_owned();
            self.disc_field(
                c,
                x + 492,
                t + 64,
                span - 492,
                "library-dest",
                &destination,
                "Destination folder",
            );
            let (entry_count, exact, probable, journal_count) = if let Ok(view) = &library_view {
                (
                    catalog.entries().len(),
                    view.duplicates_exact.len(),
                    view.duplicates_probable.len(),
                    view.journal.len(),
                )
            } else {
                let catalog_state = &self.lib.library_json["catalog"];
                let duplicates = &self.lib.library_json["duplicates"];
                (
                    catalog_state["entries"].as_u64().unwrap_or(0) as usize,
                    duplicates["exact"].as_array().map_or(0, Vec::len),
                    duplicates["probable"].as_array().map_or(0, Vec::len),
                    self.lib.library_json["journal"]
                        .as_array()
                        .map_or(0, Vec::len),
                )
            };
            let missing_count = catalog.missing_entries().len();
            c.txt(
                x,
                t + 112,
                span,
                &format!(
                    "{entry_count} CATALOGUED   /   {missing_count} MISSING   /   {exact} IDENTICAL CONTENT   /   {probable} MATCHING STRUCTURE   /   {journal_count} JOURNAL JOB(S)"
                ),
                13,
                true,
                CYAN,
            );
            let mut rows_text: Vec<(String, String, bool)> = Vec::new();
            if let Ok(scan) = &journal_scan {
                if !scan.corrupt_lines.is_empty() {
                    rows_text.push((
                        "Journal warning".to_owned(),
                        format!(
                            "{} mid-file corrupt line(s); press Recover saves to quarantine",
                            scan.corrupt_lines.len()
                        ),
                        true,
                    ));
                } else if scan.torn_tail_bytes > 0 {
                    rows_text.push((
                        "Journal warning".to_owned(),
                        format!(
                            "Torn EOF tail ({} byte(s)); press Recover saves to trim",
                            scan.torn_tail_bytes
                        ),
                        true,
                    ));
                }
            }
            for missing in catalog.missing_entries().values() {
                let title = match &missing.title {
                    crate::library_catalog::Title::Movie { name } => name.clone(),
                    crate::library_catalog::Title::Episode {
                        show,
                        season,
                        episode,
                    } => format!("{show} S{season:02}E{episode:02}"),
                };
                rows_text.push((
                    format!("Missing: {title}"),
                    missing.path.clone(),
                    true,
                ));
            }
            if let Ok(view) = &library_view {
                for row in &view.titles {
                    let detail = if row.episode {
                        let repeated = if row.repeated > 0 {
                            format!(", {} held more than once", row.repeated)
                        } else {
                            String::new()
                        };
                        format!(
                            "{} file(s) over {} season(s){repeated}",
                            row.files, row.seasons
                        )
                    } else {
                        format!("{} file(s)", row.files)
                    };
                    rows_text.push((row.title.clone(), detail, row.repeated > 0));
                }
                for badge in view
                    .duplicates_exact
                    .iter()
                    .chain(view.duplicates_probable.iter())
                {
                    rows_text.push((
                        badge.label.to_owned(),
                        format!(
                            "{} keeps {} file(s)   ·   proven by {}",
                            badge.keeper,
                            badge.members.len(),
                            badge.basis
                        ),
                        true,
                    ));
                }
                for row in &view.journal {
                    let state = match &row.note {
                        Some(note) => format!("{}   ·   {note}", row.state),
                        None => row.state.to_owned(),
                    };
                    rows_text.push((
                        row.destination.clone(),
                        format!("{state}   ·   job {}", row.job),
                        row.state != "committed",
                    ));
                }
            }
            if let Some(jobs) = self.lib.library_json["jobs"].as_array() {
                for job in jobs {
                    let id = job["job"].as_str().unwrap_or("job");
                    let action = job["action"].as_str().unwrap_or("");
                    let detail = job["detail"].as_str().unwrap_or("");
                    if !action.is_empty() {
                        rows_text.push((
                            id.to_owned(),
                            format!("{action}   ·   {detail}"),
                            action != "Confirmed",
                        ));
                    }
                }
            }
            let visual_rows = wrap_catalog_rows(&rows_text, span);
            let rows = ((sh - 200) / 28).max(1) as usize;
            self.lib.rows = rows;
            let pos = self.lib.pos.min(visual_rows.len().saturating_sub(1));
            self.lib.pos = pos;
            if visual_rows.is_empty() {
                c.txt(
                    x,
                    t + 150,
                    span,
                    "Nothing catalogued yet. Refresh the catalog to read the movie folder.",
                    17,
                    true,
                    WHITE,
                );
            }
            for (idx, (left_t, right_t, flagged)) in
                visual_rows.iter().enumerate().skip(pos).take(rows)
            {
                let y = t + 142 + (idx - pos) as i32 * 28;
                c.txt(x, y + 3, span / 2 - 12, left_t, 14, true, WHITE);
                c.txt(
                    x + span / 2,
                    y + 3,
                    span / 2,
                    right_t,
                    14,
                    false,
                    if *flagged { AMBER } else { SOFT },
                );
            }
            self.btn(
                c,
                x,
                bottom - 58,
                100,
                36,
                if pos > 0 { "lib:prev" } else { "" },
                "Previous",
                0,
            );
            self.btn(
                c,
                x + 110,
                bottom - 58,
                86,
                36,
                if pos + rows < visual_rows.len() {
                    "lib:next"
                } else {
                    ""
                },
                "Next",
                0,
            );
            let note = if library_error.is_empty() {
                self.lib.note.clone()
            } else {
                library_error
            };
            c.txt(x + 210, bottom - 50, span - 210, &note, 14, false, AMBER);
            return;
        }
        if self.lib.catalog_view {
            let cat_decl = crate::dazzle_catalog_widgets::organizer_catalog_widget();
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 120,
                cat_decl.root_title("Media catalog & duplicates"),
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 96, t + 17, 96, 34, "lib:catalog-back", "Back", 0);
            let undo_ready = self
                .lib
                .settings
                .as_ref()
                .is_some_and(|s| crate::library::organizer_undo_available(&s.movies));
            self.btn(
                c,
                x,
                t + 64,
                146,
                34,
                "lib:catalog-scan",
                cat_decl.action_label("catalog_scan", "Scan & catalog"),
                1,
            );
            self.btn(
                c,
                x + 156,
                t + 64,
                146,
                34,
                "lib:catalog-organize",
                cat_decl.action_label("organizer_preview", "Preview names"),
                0,
            );
            self.btn(
                c,
                x + 312,
                t + 64,
                146,
                34,
                "lib:catalog-apply",
                cat_decl.action_label("organizer_apply", "Apply names"),
                2,
            );
            self.btn(
                c,
                x + 468,
                t + 64,
                140,
                34,
                if undo_ready { "lib:catalog-undo" } else { "" },
                cat_decl.action_label("organizer_undo", "Undo names"),
                0,
            );
            self.btn(
                c,
                x + 618,
                t + 64,
                146,
                34,
                "lib:catalog-ingest",
                cat_decl.action_label("organizer_ingest_check", "Check ingest"),
                0,
            );
            let dups = self.lib.catalog_json["duplicate_groups"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            let entries = self.lib.catalog_json["entries"]
                .as_array()
                .or_else(|| self.lib.catalog_json["items"].as_array())
                .cloned()
                .unwrap_or_default();
            c.txt(
                x,
                t + 112,
                span,
                &format!(
                    "{} CATALOG ENTRIES   /   {} DUPLICATE GROUPS",
                    entries.len(),
                    dups.len()
                ),
                13,
                true,
                CYAN,
            );
            let mut rows_text: Vec<(String, String, bool)> = Vec::new();
            for group in &dups {
                let keeper = group["keeper"].as_str().unwrap_or("");
                let count = group["copies"].as_array().map_or(0, Vec::len);
                rows_text.push((
                    format!("Duplicate group ({count} copies)"),
                    format!("Keeper: {keeper}"),
                    true,
                ));
            }
            for entry in &entries {
                let name = entry["file_name"].as_str().unwrap_or("");
                let canon = entry["canonical_name"].as_str().unwrap_or("");
                let sig = entry["signature"].as_str().unwrap_or("ext");
                rows_text.push((name.to_owned(), format!("[{sig}] -> {canon}"), false));
            }
            let rows = ((sh - 230) / 42).max(1) as usize;
            self.lib.rows = rows;
            let pos = self.lib.pos.min(rows_text.len().saturating_sub(1));
            self.lib.pos = pos;
            for (idx, (left_t, right_t, is_dup)) in
                rows_text.iter().enumerate().skip(pos).take(rows)
            {
                let y = t + 142 + (idx - pos) as i32 * 42;
                c.txt(x, y + 4, span / 2 - 12, left_t, 14, true, if *is_dup { AMBER } else { WHITE });
                c.txt(x + span / 2, y + 4, span / 2, right_t, 14, false, SOFT);
            }
            self.btn(
                c,
                x,
                bottom - 58,
                100,
                36,
                if pos > 0 { "lib:prev" } else { "" },
                "Previous",
                0,
            );
            self.btn(
                c,
                x + 110,
                bottom - 58,
                86,
                36,
                if pos + rows < rows_text.len() { "lib:next" } else { "" },
                "Next",
                0,
            );
            c.txt(x + 210, bottom - 50, span - 210, &self.lib.note, 14, false, AMBER);
            return;
        }
        if let Some(list) = self.lib.seasons.clone() {
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(x, t + 19, span - 120, "TV seasons", 24, true, WHITE);
            self.btn(c, right - 96, t + 17, 96, 34, "lib:season-back", "Back", 0);
            c.txt(x,t+65,span,if batch{"Choose a saved season to fill in the show and episode number. Review before starting."}else{"Ending a season or series pauses automatic imports for it. Reopen any time. Files stay in place."},15,false,SOFT);
            let rows = ((sh - 200) / 62).max(1) as usize;
            self.lib.rows = rows;
            let pos = self.lib.pos.min(list.len().saturating_sub(1));
            if list.is_empty() {
                c.txt(
                    x,
                    t + 130,
                    span,
                    "No saved seasons found in your TV folder.",
                    17,
                    true,
                    WHITE,
                );
            }
            for (i, r) in list.iter().enumerate().skip(pos).take(rows) {
                let y = t + 104 + (i - pos) as i32 * 62;
                let label = format!("{}   /   Season {:02}", r.name, r.number);
                c.txt(x, y, span - 333, &label, 17, true, WHITE);
                let msg = if r.finished {
                    "Series ended".into()
                } else if r.ended {
                    "Season ended".into()
                } else if r.next == 0 {
                    "Check episode numbering".into()
                } else {
                    format!(
                        "{} saved   ·   Next S{:02}E{:02}",
                        r.count, r.number, r.next
                    )
                };
                c.txt(x, y + 24, span - 333, &msg, 14, false, SOFT);
                if batch {
                    self.btn(
                        c,
                        right - 324,
                        y + 4,
                        154,
                        36,
                        &format!("lib:season-use:{i}"),
                        "Continue",
                        if r.finished || r.ended || r.next == 0 {
                            3
                        } else {
                            2
                        },
                    );
                    self.btn(
                        c,
                        right - 160,
                        y + 4,
                        160,
                        36,
                        &format!("lib:season-new:{i}"),
                        "Next season",
                        if r.finished || r.number >= 99 { 3 } else { 0 },
                    );
                } else {
                    self.btn(
                        c,
                        right - 324,
                        y + 4,
                        154,
                        36,
                        &format!("lib:season-end:{i}"),
                        if r.ended {
                            "Reopen season"
                        } else {
                            "End season"
                        },
                        0,
                    );
                    self.btn(
                        c,
                        right - 160,
                        y + 4,
                        160,
                        36,
                        &format!("lib:season-series:{i}"),
                        if r.finished {
                            "Reopen series"
                        } else {
                            "End series"
                        },
                        0,
                    );
                }
            }
            self.btn(
                c,
                x,
                bottom - 58,
                100,
                36,
                if pos > 0 { "lib:prev" } else { "" },
                "Previous",
                0,
            );
            self.btn(
                c,
                x + 110,
                bottom - 58,
                86,
                36,
                if pos + rows < list.len() {
                    "lib:next"
                } else {
                    ""
                },
                "Next",
                0,
            );
            c.txt(
                x + 210,
                bottom - 50,
                span - 210,
                &self.lib.note,
                14,
                false,
                AMBER,
            );
            return;
        }
        c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
        c.txt(
            x,
            t + 17,
            span - if batch { 430 } else { 624 },
            if batch {
                "Disc programs"
            } else {
                "Library organizer"
            },
            24,
            true,
            WHITE,
        );
        self.btn(c, right - 38, t + 17, 38, 34, "close", "@close", 0);
        if !batch {
            // Keep Library catalog cleanly to the left of Professional Mode (right-454)
            // with 10 px clearance and well clear of the "Library organizer" heading.
            self.btn(c, right - 614, t + 17, 150, 34, "lib:library", "Library catalog", 0);
        }
        self.btn(
            c,
            right - if batch { 422 } else { 311 },
            t + 17,
            152,
            34,
            "lib:seasons",
            if batch { "Use season…" } else { "TV seasons" },
            2,
        );
        let top = t + 217;
        self.lib.rows = ((bottom - 104 - top) / 45).max(1) as usize;
        let total = if batch {
            self.lib.disc["items"].as_array().map_or(0, Vec::len)
        } else {
            self.lib.plan.changes.len() + self.lib.plan.issues.len()
        };
        let pos = self.lib.pos.min(total.saturating_sub(1));
        self.lib.pos = pos;
        let end = total.min(pos + self.lib.rows);
        if batch {
            let d = self.lib.disc.clone();
            let tv = d["tv"] == true;
            c.txt(
                x,
                t + 53,
                span - 285,
                &format!(
                    "{}    /    {} programs found",
                    d["label"].as_str().unwrap_or("DVD"),
                    total
                ),
                15,
                false,
                SOFT,
            );
            for (i, (k, label)) in [("shows", "TV series"), ("movies", "Movies")]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    right - 260 + i as i32 * 105,
                    t + 17,
                    98,
                    34,
                    &format!("lib:{k}"),
                    label,
                    if tv == (i == 0) { 2 } else { 0 },
                );
            }
            if tv {
                for (a, width, k, label) in [
                    (x, span - 310, "show", "Series name"),
                    (right - 298, 110, "season", "Season"),
                    (right - 176, 176, "first", "First episode"),
                ] {
                    c.txt(a, t + 84, width, label, 13, true, SOFT);
                    self.disc_field(c, a, t + 107, width, k, d[k].as_str().unwrap_or(""), label);
                }
            } else {
                c.txt(
                    x,
                    t + 96,
                    span,
                    "Give each movie its own name. Use | between names when splitting one program.",
                    15,
                    false,
                    SOFT,
                );
            }
            c.txt(x,t+151,span,"Leave chapters blank for a full title. To split it, enter groups such as 1-3,4-6,7-9.",14,false,SOFT);
            c.txt(
                x,
                t + 185,
                245,
                "KEEP       TITLE   /   LENGTH",
                13,
                true,
                CYAN,
            );
            c.txt(
                x + 273,
                t + 185,
                span - 530,
                if tv { "EPISODE ORDER" } else { "MOVIE NAME" },
                13,
                true,
                CYAN,
            );
            c.txt(right - 266, t + 185, 190, "CHAPTERS", 13, true, CYAN);
            c.txt(right - 72, t + 185, 72, "ORDER", 13, true, CYAN);
            let mut ep = crate::series::parse(&d, "first").unwrap_or(0);
            for i in 0..end {
                let row = &d["items"][i];
                let enabled = row["enabled"] == true;
                let start = ep;
                if enabled {
                    ep += crate::series::ranges(row).map_or(1, |v| v.len() as u64)
                }
                if i < pos {
                    continue;
                }
                let y = top + (i - pos) as i32 * 45;
                self.btn(
                    c,
                    x,
                    y,
                    50,
                    34,
                    &format!("lib:use:{i}"),
                    if enabled { "Yes" } else { "Skip" },
                    if enabled { 2 } else { 0 },
                );
                c.txt(
                    x + 63,
                    y + 5,
                    206,
                    &format!(
                        "#{}   ·   {} min   ·   {} ch",
                        row["title"], row["minutes"], row["chapters"]
                    ),
                    14,
                    true,
                    if enabled { WHITE } else { MUTED },
                );
                if tv {
                    let text = if !enabled {
                        "Excluded".into()
                    } else if start == 0 {
                        "Set first episode".into()
                    } else if ep > start + 1 {
                        format!("Episodes {start} – {}", ep - 1)
                    } else {
                        format!("Episode {start:02}")
                    };
                    c.txt(
                        x + 273,
                        y + 5,
                        span - 550,
                        &text,
                        15,
                        true,
                        if enabled { WHITE } else { MUTED },
                    );
                } else {
                    self.disc_field(
                        c,
                        x + 273,
                        y,
                        span - 550,
                        &format!("name:{i}"),
                        row["name"].as_str().unwrap_or(""),
                        "Enter movie name",
                    )
                }
                self.disc_field(
                    c,
                    right - 266,
                    y,
                    182,
                    &format!("ranges:{i}"),
                    row["ranges"].as_str().unwrap_or(""),
                    "All chapters",
                );
                self.btn(
                    c,
                    right - 74,
                    y,
                    34,
                    34,
                    if i == 0 {
                        String::new()
                    } else {
                        format!("lib:up:{i}")
                    }
                    .as_str(),
                    "↑",
                    0,
                );
                self.btn(
                    c,
                    right - 36,
                    y,
                    34,
                    34,
                    if i + 1 == total {
                        String::new()
                    } else {
                        format!("lib:down:{i}")
                    }
                    .as_str(),
                    "↓",
                    0,
                );
            }
            self.btn(
                c,
                right - 282,
                bottom - 59,
                114,
                38,
                "lib:suggest",
                "Ask AI",
                0,
            );
            self.btn(
                c,
                right - 158,
                bottom - 59,
                158,
                38,
                "lib:import",
                "Start selected",
                1,
            );
        } else if let Some(s) = self.lib.settings.clone() {
            // TV seasons spans right-311..right-159; keep Professional Mode left of it with a 9 px gap.
            self.btn(c, right - 454, t + 17, 134, 34, "adv:open", "Professional Mode", if self.adv_open { 2 } else { 0 });
            self.btn(c, right - 147, t + 17, 98, 34, "lib:scan", "Refresh", 0);
            c.txt(
                x,
                t + 57,
                span - 160,
                &format!(
                    "Movies     {}{}",
                    s.movies.display(),
                    s.network
                        .as_ref()
                        .map(|p| format!("   ·   {}", p.display()))
                        .unwrap_or_default()
                ),
                15,
                false,
                SOFT,
            );
            c.txt(
                x,
                t + 85,
                span - 165,
                &format!("TV shows     {}", s.tv.display()),
                15,
                true,
                WHITE,
            );
            self.btn(c, right - 152, t + 78, 152, 34, "lib:tv", "TV folder…", 0);
            self.btn(
                c,
                x,
                t + 121,
                238,
                36,
                "lib:group",
                if s.group {
                    "Group new sequels  ·  On"
                } else {
                    "Group new sequels  ·  Off"
                },
                if s.group { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 249,
                t + 121,
                260,
                36,
                "lib:review",
                if s.review {
                    "DVD titles  ·  Always review"
                } else {
                    "DVD titles  ·  Automatic"
                },
                if s.review { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 518,
                t + 121,
                110,
                36,
                "lib:catalog",
                "Catalog",
                if !self.lib.plan.duplicates.is_empty() { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 636,
                t + 121,
                110,
                36,
                "lib:formats",
                "Formats",
                0,
            );
            self.btn(
                c,
                right - 152,
                t + 121,
                152,
                36,
                "lib:queen",
                "Ask AI",
                0,
            );
            let count = self.lib.plan.changes.iter().filter(|x| x.enabled).count();
            c.txt(
                x,
                t + 181,
                span,
                &format!(
                    "{} FILES SCANNED   /   {count} SELECTED   /   {} CATALOG   /   {} DUP GROUPS   /   {} TO CHECK",
                    self.lib.plan.count,
                    self.lib.plan.catalog_entries,
                    self.lib.plan.duplicates.len(),
                    self.lib.plan.issues.len()
                ),
                13,
                true,
                CYAN,
            );
            if total == 0 && self.lib.waiting.is_none() {
                c.panel(x, top, span, 96, 12, FIELD, LINE);
                c.txt(
                    x + 18,
                    top + 15,
                    span - 36,
                    "No moves suggested",
                    18,
                    true,
                    WHITE,
                );
                c.txt(
                    x + 18,
                    top + 49,
                    span - 36,
                    "Single movies stay here. A matching sequel can start a collection.",
                    15,
                    false,
                    SOFT,
                )
            }
            for i in pos..end {
                let y = top + (i - pos) as i32 * 45;
                if let Some(m) = self.lib.plan.changes.get(i) {
                    let (from, to, ai, on) = (m.from.clone(), m.to.clone(), m.ai, m.enabled);
                    self.btn(
                        c,
                        x,
                        y,
                        72,
                        34,
                        &format!("lib:move:{i}"),
                        if on { "Move" } else { "Skip" },
                        if on { 2 } else { 0 },
                    );
                    c.txt(
                        x + 88,
                        y + 5,
                        span / 2 - 106,
                        &from.file_name().unwrap_or_default().to_string_lossy(),
                        14,
                        true,
                        WHITE,
                    );
                    let dest = if let Ok(rel) = to.strip_prefix(&s.tv) {
                        PathBuf::from("TV").join(rel)
                    } else {
                        to.strip_prefix(&s.movies).unwrap_or(&to).into()
                    };
                    c.txt(
                        x + span / 2,
                        y + 5,
                        span / 2,
                        &format!("{}→  {}", if ai { "AI  " } else { "" }, dest.display()),
                        14,
                        false,
                        if ai { AMBER } else { SOFT },
                    );
                } else {
                    c.txt(
                        x,
                        y + 5,
                        span,
                        &self.lib.plan.issues[i - self.lib.plan.changes.len()],
                        14,
                        false,
                        AMBER,
                    );
                }
            }
            self.btn(
                c,
                right - 332,
                bottom - 59,
                159,
                38,
                "lib:undo",
                if self.lib.confirm {
                    "Confirm undo"
                } else {
                    "Undo last move"
                },
                0,
            );
            self.btn(
                c,
                right - 163,
                bottom - 59,
                163,
                38,
                if count > 0 { "lib:apply" } else { "" },
                &format!("Move selected ({count})"),
                1,
            );
        }
        c.line(x, bottom - 102, right, bottom - 102, 1., LINE);
        c.txt(x, bottom - 95, span, &self.lib.note, 14, true, SOFT);
        self.btn(
            c,
            x,
            bottom - 59,
            88,
            38,
            if pos > 0 { "lib:prev" } else { "" },
            "Previous",
            0,
        );
        self.btn(
            c,
            x + 98,
            bottom - 59,
            76,
            38,
            if end < total { "lib:next" } else { "" },
            "Next",
            0,
        );
        if total > 0 {
            c.txt(
                x + 192,
                bottom - 51,
                180,
                &format!("{} – {end}  of  {total}", pos + 1),
                14,
                false,
                SOFT,
            )
        }
    }
}

// Runs offscreen: start(true) creates no window and the layout is drawn on an in-memory canvas.
#[test]
fn series_library_review_controls() {
    let _env_lock = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("library-layout");
    let mut a = App::new(start(true));
    let dir = home().join(id()).join("Movies");
    fs::create_dir_all(&dir).unwrap();
    a.cfg.dest = dir.display().to_string();
    a.edit = a.cfg.clone();
    a.jobs.clear();
    a.lib.settings = Some(Shelves::load(&dir));
    a.page = Page::Library;
    let cfg = Shelves::load(&dir);
    let season = cfg.make_season("Dexter", 1).unwrap();
    for ep in 1..=3 {
        fs::write(season.join(format!("Dexter - S01E{ep:02}.mp4")), b"video").unwrap();
    }
    a.action("lib:seasons").unwrap();
    assert_eq!(a.lib.seasons.as_ref().unwrap()[0].next, 4);
    for k in ["lib:season-end:0", "lib:season-series:0"] {
        a.action(k).unwrap();
        assert!(cfg.ended("Dexter", 1));
        assert_eq!(cfg.ended("Dexter", 2), k.contains("series"));
        a.action(k).unwrap();
        assert!(!cfg.ended("Dexter", 1));
    }
    a.batch_editor(serde_json::json!({"tv":true,"items":[]}));
    a.action("lib:seasons").unwrap();
    a.action("lib:season-use:0").unwrap();
    assert_eq!(a.lib.disc["first"], "4");
    a.action("lib:seasons").unwrap();
    a.action("lib:season-new:0").unwrap();
    assert_eq!(a.lib.disc["first"], "1");
    assert_eq!(a.lib.disc["season"], "2");
    a.page = Page::Library;
    for name in [
        "Cinderella.mp4",
        "Cinderella 2.mp4",
        "South Park - S01E02.mkv",
    ] {
        fs::write(dir.join(name), b"video").unwrap()
    }
    a.lib.plan = crate::library::scan(a.lib.settings.as_ref().unwrap(), None, false).unwrap();
    assert_eq!(a.lib.plan.changes.len(), 3);
    a.action("lib:move:0").unwrap();
    a.action("lib:move:0").unwrap();
    for page in [Page::Library, Page::Batch] {
        if page == Page::Batch {
            let items:Vec<_>=(1..=26).map(|n|serde_json::json!({"enabled":true,"title":n,"minutes":22,"chapters":4,"name":"","ranges":""})).collect();
            a.batch_editor(serde_json::json!({"label":"SOUTH_PARK_S01_D01","tv":true,"show":"South Park","season":"1","first":"1","items":items}));
        }
        for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            for (i, r) in a.hits.iter().enumerate() {
                assert!(r.x >= 0 && r.y >= 0 && c.px(r.x + r.w) <= w && c.px(r.y + r.h) <= h);
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x
                            || b.x + b.w <= r.x
                            || r.y + r.h <= b.y
                            || b.y + b.h <= r.y,
                        "{} vs {}",
                        r.action,
                        b.action
                    )
                }
            }
            if w == 1200 {
                c.save(
                    &home()
                        .join(if page == Page::Library {
                            "library.bmp"
                        } else {
                            "batch.bmp"
                        })
                        .display()
                        .to_string(),
                )
            }
        }
    }
    a.action("lib:edit:show").unwrap();
    a.input("South Park (1997)");
    a.action("lib:edit:first").unwrap();
    a.input("27");
    assert_eq!(a.lib.disc["first"], "27");
    assert_eq!(a.lib.disc["show"], "South Park (1997)");
    a.action("lib:next").unwrap();
    assert!(a.lib.pos > 0);
    a.action("lib:prev").unwrap();
    a.action("lib:use:0").unwrap();
    a.action("lib:down:0").unwrap();
    assert_eq!(a.lib.disc["items"][1]["enabled"], false);
    a.action("lib:movies").unwrap();
    a.action("lib:edit:name:0").unwrap();
    a.input("First movie");
    assert_eq!(a.lib.disc["items"][0]["name"], "First movie");
}

// Every dialog and Advanced panel, at the minimum, default and large window sizes and at the
// physical client sizes those windows take at 100%, 125%, 150% and 200% display scaling,
// including the SurfaceLT default window (1838x1171 physical at 150%). Runs offscreen.
#[test]
fn dialog_and_advanced_controls_stay_inside_the_window() {
    let _env_lock = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("dialog-layout");
    let mut a = App::new(start(true));
    let dir = home().join(id()).join("Movies");
    fs::create_dir_all(&dir).unwrap();
    a.cfg.dest = dir.display().to_string();
    a.edit = a.cfg.clone();
    let settings = Shelves::load(&dir);
    a.lib.plan = crate::library::scan(&settings, None, false).unwrap_or_default();
    a.lib.settings = Some(settings);
    a.cap_sources = crate::capture::list_sources();
    let screens: [(&str, Page, bool); 14] = [
        ("main", Page::Main, false),
        ("settings", Page::Settings, false),
        ("details", Page::Details, false),
        ("connections", Page::Connections, false),
        ("quality", Page::Quality, false),
        ("preview", Page::Preview, false),
        ("capture", Page::Capture, false),
        ("capture-professional", Page::Capture, false),
        ("library", Page::Library, false),
        ("batch", Page::Batch, false),
        ("advanced-main", Page::Main, true),
        ("advanced-connections", Page::Connections, true),
        ("advanced-review", Page::Details, true),
        ("advanced-library", Page::Library, true),
    ];
    // Physical client sizes. Canvas::new derives the layout scale from the client size, so a
    // display scale factor only changes the physical size a given window occupies.
    let sizes: [(&str, i32, i32); 9] = [
        ("minimum 920x610", 920, 610),
        ("default 1200x750 at 100%", 1200, 750),
        ("1920x1080", 1920, 1080),
        ("default at 125%", 1500, 938),
        ("default at 150%", 1800, 1125),
        ("default at 200%", 2400, 1500),
        ("minimum at 150%", 1380, 915),
        ("minimum at 200%", 1840, 1220),
        ("SurfaceLT default window at 150%", 1838, 1171),
    ];
    for (name, page, adv) in screens {
        a.page = page;
        a.adv_open = adv;
        a.edit.extra.capture_mode = if name == "capture-professional" { "professional" } else { "basic" }.into();
        for (label, w, h) in sizes {
            let mut c = Canvas::new(w, h);
            a.draw(&mut c);
            let lw = (c.w as f32 / c.scale) as i32;
            let lh = (c.h as f32 / c.scale) as i32;
            assert!(!a.hits.is_empty(), "{name} at {label}: no controls drawn");
            if adv {
                // Controls hidden under the Advanced panel must not stay clickable.
                assert!(
                    a.hits.iter().all(|r| r.action.starts_with("adv:") || r.action == "apply"),
                    "{name} at {label}: a control under the Advanced panel is still clickable"
                );
            }
            if adv && page == Page::Connections {
                assert!(
                    a.hits.iter().any(|r| r.action == "adv:serve_start"),
                    "{name} at {label}: Serve control missing"
                );
            }
            for (i, r) in a.hits.iter().enumerate() {
                // Out of bounds or clipped: the whole control, including its 3 px focus ring,
                // must lie inside the logical window and the physical client area.
                assert!(
                    r.x >= 3
                        && r.y >= 3
                        && r.x + r.w <= lw - 3
                        && r.y + r.h <= lh - 3
                        && c.px(r.x + r.w) <= w
                        && c.px(r.y + r.h) <= h,
                    "{name} at {label}: {} ({},{} {}x{}) outside {}x{} logical",
                    r.action,
                    r.x,
                    r.y,
                    r.w,
                    r.h,
                    lw,
                    lh
                );
                // A click resolves to the first hit region under the pointer, so an overlap
                // would make the later control unreachable.
                for b in &a.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x
                            || b.x + b.w <= r.x
                            || r.y + r.h <= b.y
                            || b.y + b.h <= r.y,
                        "{name} at {label}: {} overlaps {}",
                        r.action,
                        b.action
                    )
                }
            }
        }
    }
}

#[test]
fn library_catalog_button_clears_title_and_opens_with_studio_json_movie_folder() {
    let _env_lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("library-catalog-ui-studio-json");
    let movies = data.path.join("Movies");
    fs::create_dir_all(&movies).unwrap();
    fs::write(movies.join("Arrival.2016.mp4"), b"arrival movie content").unwrap();

    // Configure disc.movie_folder ONLY in studio.json (no legacy settings file).
    fs::write(
        data.path.join("studio.json"),
        serde_json::json!({
            "overrides": {
                "disc.movie_folder": movies.display().to_string(),
            }
        })
        .to_string(),
    )
    .unwrap();

    let mut a = App::new(start(true));
    assert_eq!(a.cfg.dest, movies.display().to_string());
    a.action("lib:open").unwrap();
    assert!(a.page == Page::Library);

    // Verify "Library catalog" button never overlaps "Library organizer" heading
    // and never collides with any other header control across sizes.
    for (w, h) in [(920, 610), (1200, 750), (1920, 1080)] {
        let mut c = Canvas::new(w, h);
        a.draw(&mut c);
        let lw = (c.w as f32 / c.scale) as i32;
        let sw = (lw - 44).min(960);
        let x = (lw - sw) / 2 + 26;
        let lib_btn = a
            .hits
            .iter()
            .find(|r| r.action == "lib:library")
            .expect("Library catalog button present");
        assert!(
            lib_btn.x >= x + 284,
            "Library catalog button ({}) overlaps Library organizer heading starting at {x}",
            lib_btn.x
        );
        for (i, r) in a.hits.iter().enumerate() {
            for b in &a.hits[i + 1..] {
                assert!(
                    r.x + r.w <= b.x
                        || b.x + b.w <= r.x
                        || r.y + r.h <= b.y
                        || b.y + b.h <= r.y,
                    "{} overlaps {}",
                    r.action,
                    b.action
                );
            }
        }
    }

    // Clicking "Library catalog" opens the live Library Catalog view even while
    // organizer scan may be running, without getting stuck on movie-folder gate.
    a.action("lib:library").unwrap();
    assert!(a.lib.library_view, "Library catalog view must open");
    assert!(
        !a.lib.note.contains("Connect the movie folder first"),
        "unexpected organizer gate error: {}",
        a.lib.note
    );
    assert!(
        a.lib.note.contains("Catalogued 1 file(s)"),
        "expected scanned catalog note, got: {}",
        a.lib.note
    );
    let mut c = Canvas::new(1200, 750);
    a.draw(&mut c);
    for expected in [
        "lib:library-back",
        "lib:library-refresh",
        "lib:library-save",
        "lib:library-recover",
        "lib:edit:library-dest",
    ] {
        assert!(
            a.hits.iter().any(|h| h.action == expected),
            "missing Library catalog view control {expected}"
        );
    }

    // Even when NO movie folder is configured anywhere, clicking "Library catalog"
    // must still open the live Library Catalog view without blocking on TV-shows gate
    // and without creating missing directories.
    drop(a);
    let data2 = crate::overrides::TestDataDir::new("library-catalog-ui-no-folder");
    let mut a2 = App::new(start(true));
    assert!(a2.cfg.dest.is_empty());
    a2.action("lib:open").unwrap();
    a2.action("lib:library").unwrap();
    assert!(a2.lib.library_view, "Library catalog opens without movie folder");
    assert!(
        !a2.lib.note.contains("Connect the movie folder first"),
        "must not block on TV-shows movie-folder gate: {}",
        a2.lib.note
    );
    assert!(
        !data2.path.join("library-catalog").exists(),
        "opening empty Library catalog must not create missing directory"
    );

    // Duplicate row details with long keeper paths wrap across multiple visual
    // rows instead of clipping the trailing basis text with an ellipsis.
    let sample_rows = vec![(
        "Identical content".to_owned(),
        "/tmp/library-media-folder/science-fiction/Dune.2021.copy.mp4 keeps 2 file(s)   ·   proven by digest".to_owned(),
        true,
    )];
    for span in [824, 908] {
        let wrapped = wrap_catalog_rows(&sample_rows, span);
        assert!(
            wrapped.len() >= 2,
            "duplicate detail should wrap at span {span}: {wrapped:?}"
        );
        let right_max = ((span / 2 - 16) / 8).max(18) as usize;
        for (_, right_line, _) in &wrapped {
            assert!(
                right_line.chars().count() <= right_max,
                "wrapped line exceeds column budget ({right_max}): {right_line:?}"
            );
            assert!(!right_line.contains('…'), "unexpected ellipsis: {right_line:?}");
        }
        let joined = wrapped
            .iter()
            .map(|(_, r, _)| r.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(joined.contains("Dune.2021.copy.mp4"), "{joined}");
        assert!(joined.contains("keeps 2 file(s)"), "{joined}");
        assert!(joined.contains("proven by digest"), "{joined}");
    }
}
