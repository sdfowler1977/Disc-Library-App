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

enum ConvertEvent {
    Progress(f32, String),
    Done(R<String>),
}

enum StreamUiEvent {
    Progress {
        segments: usize,
        bytes: u64,
        episodes: usize,
        note: String,
    },
    Done(R<disc_library::stream_ingest::StreamIngestSummary>),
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
    convert_view: bool,
    profiles: ProfilePanel,
    convert_src: String,
    convert_out: String,
    convert_suggestion: String,
    convert_format: usize,
    convert_lossless: bool,
    convert_height: u32,
    convert_upscale_mode: usize,
    convert_bit_depth: u16,
    convert_loudness: usize,
    convert_restore: usize,
    convert_split_chapters: bool,
    convert_audio_track: usize,
    convert_aac_kbps: u32,
    convert_pct: f32,
    convert_job: Option<Receiver<ConvertEvent>>,
    stream_view: bool,
    radio: RadioPanel,
    stream_tab: usize,
    stream_url: String,
    stream_title: String,
    stream_out: String,
    stream_max_height: u32,
    stream_episode_split: bool,
    stream_sched_dur_secs: u64,
    stream_sched_recur: usize,
    stream_radio_query: String,
    stream_wish_artist: String,
    stream_wish_title: String,
    stream_stop: Arc<AtomicBool>,
    stream_job: Option<Receiver<StreamUiEvent>>,
    stream_segments: usize,
    stream_bytes: u64,
    stream_episodes: usize,
    stream_outputs: Vec<PathBuf>,
    resync_view: bool,
    resync_src: String,
    resync_ref: String,
    resync_offset_ms: i64,
    resync_speed_preset: usize,
    resync_in_place: bool,
    resync_pct: f32,
    resync_job: Option<Receiver<ConvertEvent>>,
    extensions_draft: String,
    probe_content: bool,
    catalog_json: DiscPlan,
    library_json: DiscPlan,
    search_query: String,
    search_json: DiscPlan,
    search_view: bool,
    search_filters_open: bool,
    search_filters_page: usize,
    search_saved_open: bool,
    search_format: String,
    search_year_min: String,
    search_year_max: String,
    search_resolution: String,
    search_codec: String,
    search_audio_language: String,
    search_subtitle_language: String,
    search_genre: String,
    search_collection: String,
    search_person: String,
    search_actor: String,
    search_director: String,
    search_artist: String,
    search_album: String,
    search_min_bitrate: String,
    search_max_bitrate: String,
    search_min_duration: String,
    search_max_duration: String,
    search_has_duplicate: Option<bool>,
    search_include_nfo: Option<bool>,
    search_sort_field: String,
    search_sort_desc: bool,
    search_limit: String,
    search_offset: String,
    search_workers: String,
    search_saved_name: String,
    search_saved_list: Vec<DiscPlan>,
    search_saved_pos: usize,
    search_active_saved: Option<String>,
}
impl App {
    fn sync_convert_output(&mut self) {
        let src_str = self.lib.convert_src.trim();
        if src_str.is_empty() {
            return;
        }
        let src = PathBuf::from(src_str);
        let fmt = crate::file_convert::TargetFormat::ALL
            [self.lib.convert_format.min(crate::file_convert::TargetFormat::ALL.len() - 1)];
        let extension = if self.lib.profiles.open {
            self.lib.profiles.preset.container.as_str()
        } else { fmt.extension() };
        let out = if src.is_dir() {
            let name = src
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("batch");
            src.with_file_name(format!("{name}-{extension}"))
        } else {
            let candidate = src.with_extension(extension);
            if candidate == src {
                let stem = src
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("converted");
                src.with_file_name(format!("{stem}-converted.{extension}"))
            } else {
                candidate
            }
        };
        self.lib.convert_out = out.display().to_string();
        self.lib.convert_suggestion.clone_from(&self.lib.convert_out);
    }

    fn open_converter_with(&mut self, source: Option<PathBuf>) {
        self.page = Page::Library;
        if self.lib.settings.is_none() && !self.cfg.dest.trim().is_empty() {
            self.lib.settings = Some(Shelves::load(std::path::Path::new(&self.cfg.dest)));
        }
        self.lib.convert_view = true;
        if let Err(error) = crate::engine_cli::sync_memory_budget_settings() {
            self.lib.note = error;
        }
        self.lib.stream_view = false;
        self.lib.resync_view = false;
        self.lib.library_view = false;
        self.lib.catalog_view = false;
        self.lib.formats_view = false;
        self.lib.seasons = None;
        self.lib.field.clear();
        if self.lib.convert_bit_depth == 0 {
            self.lib.convert_bit_depth = 16;
        }
        if self.lib.convert_aac_kbps == 0 {
            self.lib.convert_aac_kbps = 256;
        }
        if let Some(path) = source {
            self.lib.convert_src = path.display().to_string();
            self.sync_convert_output();
            self.lib.note = "Choose a target format and click Convert now.".into();
        } else if self.lib.note.is_empty() {
            self.lib.note =
                "Pick a video, audio file, or batch folder to convert in pure Rust.".into();
        }
    }

    fn open_stream_capture(&mut self) {
        self.page = Page::Library;
        if self.lib.settings.is_none() && !self.cfg.dest.trim().is_empty() {
            self.lib.settings = Some(Shelves::load(std::path::Path::new(&self.cfg.dest)));
        }
        self.lib.stream_view = true;
        self.lib.radio.visible = false;
        self.lib.convert_view = false;
        self.lib.resync_view = false;
        self.lib.library_view = false;
        self.lib.catalog_view = false;
        self.lib.formats_view = false;
        self.lib.seasons = None;
        self.lib.field.clear();
        if self.lib.stream_out.trim().is_empty() && !self.cfg.dest.trim().is_empty() {
            self.lib.stream_out = self.cfg.dest.clone();
        }
        if self.lib.stream_title.trim().is_empty() {
            self.lib.stream_title = "Stream Capture".into();
        }
        if !self.lib.stream_episode_split && self.lib.stream_segments == 0 {
            self.lib.stream_episode_split = true;
        }
        if self.lib.stream_sched_dur_secs == 0 {
            self.lib.stream_sched_dur_secs = 60;
        }
        if self.lib.note.is_empty() {
            self.lib.note =
                "Paste an HLS (.m3u8), MPEG-DASH (.mpd), RTSP, MPEG-TS, ICY Radio, or Podcast RSS URL.".into();
        }
    }

    fn open_audio_resync(&mut self, source: Option<PathBuf>) {
        self.page = Page::Library;
        if self.lib.settings.is_none() && !self.cfg.dest.trim().is_empty() {
            self.lib.settings = Some(Shelves::load(std::path::Path::new(&self.cfg.dest)));
        }
        self.lib.resync_view = true;
        self.lib.convert_view = false;
        self.lib.stream_view = false;
        self.lib.library_view = false;
        self.lib.catalog_view = false;
        self.lib.formats_view = false;
        self.lib.seasons = None;
        self.lib.field.clear();
        if let Some(p) = source {
            self.lib.resync_src = p.display().to_string();
        }
        if self.lib.note.is_empty() {
            self.lib.note = "Pick an MP4 to inspect or resync losslessly (zero video re-encoding).".into();
        }
    }

    fn poll_library(&mut self) -> bool {
        let mut change = self.poll_radio();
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
        let mut convert_done = false;
        if let Some(rx) = &self.lib.convert_job {
            loop {
                match rx.try_recv() {
                    Ok(ConvertEvent::Progress(pct, msg)) => {
                        self.lib.convert_pct = pct.clamp(0.0, 1.0);
                        self.lib.note = msg;
                        change = true;
                    }
                    Ok(ConvertEvent::Done(Ok(summary))) => {
                        self.lib.convert_pct = 1.0;
                        self.lib.note = format!("Done · {summary}");
                        self.status = format!("Conversion complete: {summary}");
                        convert_done = true;
                        change = true;
                        break;
                    }
                    Ok(ConvertEvent::Done(Err(err))) => {
                        self.lib.convert_pct = 0.0;
                        self.lib.note = format!("Error: {err}");
                        self.status = format!("Conversion failed: {err}");
                        convert_done = true;
                        change = true;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        convert_done = true;
                        change = true;
                        break;
                    }
                }
            }
        }
        if convert_done {
            self.lib.convert_job = None;
        }
        let mut resync_done = false;
        if let Some(rx) = &self.lib.resync_job {
            loop {
                match rx.try_recv() {
                    Ok(ConvertEvent::Progress(pct, msg)) => {
                        self.lib.resync_pct = pct.clamp(0.0, 1.0);
                        self.lib.note = msg;
                        change = true;
                    }
                    Ok(ConvertEvent::Done(Ok(summary))) => {
                        self.lib.resync_pct = 1.0;
                        self.lib.note = format!("Done · {summary}");
                        self.status = format!("Audio resync complete: {summary}");
                        resync_done = true;
                        change = true;
                        break;
                    }
                    Ok(ConvertEvent::Done(Err(err))) => {
                        self.lib.resync_pct = 0.0;
                        self.lib.note = format!("Error: {err}");
                        self.status = format!("Audio resync failed: {err}");
                        resync_done = true;
                        change = true;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        resync_done = true;
                        change = true;
                        break;
                    }
                }
            }
        }
        if resync_done {
            self.lib.resync_job = None;
        }
        let mut stream_done = false;
        if let Some(rx) = &self.lib.stream_job {
            loop {
                match rx.try_recv() {
                    Ok(StreamUiEvent::Progress {
                        segments,
                        bytes,
                        episodes,
                        note,
                    }) => {
                        self.lib.stream_segments = segments;
                        self.lib.stream_bytes = bytes;
                        self.lib.stream_episodes = episodes;
                        self.lib.note = note;
                        change = true;
                    }
                    Ok(StreamUiEvent::Done(Ok(summary))) => {
                        self.lib.stream_segments = summary.segments_captured;
                        self.lib.stream_bytes = summary.bytes_written;
                        self.lib.stream_episodes = summary.episodes_split;
                        self.lib.stream_outputs = summary.output_files.clone();
                        let note = format!(
                            "Done · {} · {} segment(s) · {:.2} MiB · {} file(s)",
                            summary.protocol.label(),
                            summary.segments_captured,
                            summary.bytes_written as f64 / (1024.0 * 1024.0),
                            summary.output_files.len()
                        );
                        self.lib.note = note.clone();
                        self.status = format!("Stream capture complete: {note}");
                        stream_done = true;
                        change = true;
                        break;
                    }
                    Ok(StreamUiEvent::Done(Err(err))) => {
                        self.lib.note = format!("Blocked / Error: {err}");
                        self.status = format!("Stream capture stopped: {err}");
                        stream_done = true;
                        change = true;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        stream_done = true;
                        change = true;
                        break;
                    }
                }
            }
        }
        if stream_done {
            self.lib.stream_job = None;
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
        let direct_field: Option<&mut String> = match self.lib.field.as_str() {
            "convert-src" => Some(&mut self.lib.convert_src),
            "convert-out" => Some(&mut self.lib.convert_out),
            "stream-url" => Some(&mut self.lib.stream_url),
            "stream-title" => Some(&mut self.lib.stream_title),
            "stream-out" => Some(&mut self.lib.stream_out),
            "stream-radio-q" => Some(&mut self.lib.stream_radio_query),
            "stream-wish-artist" => Some(&mut self.lib.stream_wish_artist),
            "stream-wish-title" => Some(&mut self.lib.stream_wish_title),
            "resync-src" => Some(&mut self.lib.resync_src),
            "resync-ref" => Some(&mut self.lib.resync_ref),
            "library-search" => Some(&mut self.lib.search_query),
            "library-search-genre" => Some(&mut self.lib.search_genre),
            "library-search-collection" => Some(&mut self.lib.search_collection),
            "library-search-person" => Some(&mut self.lib.search_person),
            "library-search-actor" => Some(&mut self.lib.search_actor),
            "library-search-director" => Some(&mut self.lib.search_director),
            "library-search-artist" => Some(&mut self.lib.search_artist),
            "library-search-album" => Some(&mut self.lib.search_album),
            "library-search-min-bitrate" => Some(&mut self.lib.search_min_bitrate),
            "library-search-max-bitrate" => Some(&mut self.lib.search_max_bitrate),
            "library-search-audio-lang" => Some(&mut self.lib.search_audio_language),
            "library-search-sub-lang" => Some(&mut self.lib.search_subtitle_language),
            "library-search-codec" => Some(&mut self.lib.search_codec),
            "library-search-resolution" => Some(&mut self.lib.search_resolution),
            "library-search-year-min" => Some(&mut self.lib.search_year_min),
            "library-search-year-max" => Some(&mut self.lib.search_year_max),
            "library-search-min-dur" => Some(&mut self.lib.search_min_duration),
            "library-search-max-dur" => Some(&mut self.lib.search_max_duration),
            "library-search-limit" => Some(&mut self.lib.search_limit),
            "library-search-offset" => Some(&mut self.lib.search_offset),
            "library-search-workers" => Some(&mut self.lib.search_workers),
            "library-saved-name" => Some(&mut self.lib.search_saved_name),
            _ => None,
        };
        if let Some(target) = direct_field {
            if self.all {
                target.clear();
                self.all = false;
            }
            for ch in text.chars() {
                if ch == '\u{8}' {
                    target.pop();
                } else if !ch.is_control() && target.len() < 640 {
                    target.push(ch);
                }
            }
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
    fn library_search_sort_field(&self) -> String {
        let field = self.lib.search_sort_field.trim();
        if !field.is_empty() && crate::library_search::SORT_FIELDS.contains(&field) {
            return field.to_owned();
        }
        crate::engine_cli::runtime_settings()
            .ok()
            .and_then(|settings| settings.get_text("library.search.default_sort").ok())
            .map(|text| text.trim().to_owned())
            .filter(|text| crate::library_search::SORT_FIELDS.contains(&text.as_str()))
            .unwrap_or_else(|| "title".to_owned())
    }
    fn library_search_filter_count(&self) -> usize {
        let mut count = 0usize;
        for field in [
            &self.lib.search_format,
            &self.lib.search_year_min,
            &self.lib.search_year_max,
            &self.lib.search_resolution,
            &self.lib.search_codec,
            &self.lib.search_audio_language,
            &self.lib.search_subtitle_language,
            &self.lib.search_genre,
            &self.lib.search_collection,
            &self.lib.search_person,
            &self.lib.search_actor,
            &self.lib.search_director,
            &self.lib.search_artist,
            &self.lib.search_album,
            &self.lib.search_min_bitrate,
            &self.lib.search_max_bitrate,
            &self.lib.search_min_duration,
            &self.lib.search_max_duration,
            &self.lib.search_limit,
            &self.lib.search_offset,
            &self.lib.search_workers,
        ] {
            if !field.trim().is_empty() {
                count += 1;
            }
        }
        if self.lib.search_has_duplicate.is_some() {
            count += 1;
        }
        if self.lib.search_include_nfo.is_some() {
            count += 1;
        }
        count
    }
    fn clear_library_search_filters(&mut self) {
        self.lib.search_format.clear();
        self.lib.search_year_min.clear();
        self.lib.search_year_max.clear();
        self.lib.search_resolution.clear();
        self.lib.search_codec.clear();
        self.lib.search_audio_language.clear();
        self.lib.search_subtitle_language.clear();
        self.lib.search_genre.clear();
        self.lib.search_collection.clear();
        self.lib.search_person.clear();
        self.lib.search_actor.clear();
        self.lib.search_director.clear();
        self.lib.search_artist.clear();
        self.lib.search_album.clear();
        self.lib.search_min_bitrate.clear();
        self.lib.search_max_bitrate.clear();
        self.lib.search_min_duration.clear();
        self.lib.search_max_duration.clear();
        self.lib.search_has_duplicate = None;
        self.lib.search_include_nfo = None;
        self.lib.search_sort_field.clear();
        self.lib.search_sort_desc = false;
        self.lib.search_limit.clear();
        self.lib.search_offset.clear();
        self.lib.search_workers.clear();
        self.lib.search_active_saved = None;
        self.lib.search_filters_page = 0;
    }
    fn parse_library_search_int(&self, raw: &str, key: &str) -> R<Option<i64>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        let parsed = trimmed
            .parse::<i64>()
            .map_err(|_| format!("The library search {key} must be a whole number"))?;
        if parsed < 0 {
            return Err(format!(
                "The library search {key} must be a whole number of 0 or more"
            ));
        }
        Ok(Some(parsed))
    }
    fn parse_library_search_uint(&self, raw: &str, key: &str) -> R<Option<u64>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        trimmed
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("The library search {key} must be a whole number of 0 or more"))
    }
    fn build_library_search_query_payload(&self) -> R<DiscPlan> {
        let mut input = serde_json::json!({});
        let query = self.lib.search_query.trim();
        if !query.is_empty() {
            input["query"] = query.into();
        }
        for (key, value) in [
            ("format", self.lib.search_format.trim()),
            ("resolution", self.lib.search_resolution.trim()),
            ("codec", self.lib.search_codec.trim()),
            ("audio_language", self.lib.search_audio_language.trim()),
            ("subtitle_language", self.lib.search_subtitle_language.trim()),
            ("genre", self.lib.search_genre.trim()),
            ("collection", self.lib.search_collection.trim()),
            ("person", self.lib.search_person.trim()),
            ("actor", self.lib.search_actor.trim()),
            ("director", self.lib.search_director.trim()),
            ("artist", self.lib.search_artist.trim()),
            ("album", self.lib.search_album.trim()),
        ] {
            if !value.is_empty() {
                input[key] = value.into();
            }
        }
        if let Some(v) = self.parse_library_search_uint(
            &self.lib.search_min_bitrate,
            "min_bitrate_bps",
        )? {
            input["min_bitrate_bps"] = v.into();
        }
        if let Some(v) = self.parse_library_search_uint(
            &self.lib.search_max_bitrate,
            "max_bitrate_bps",
        )? {
            input["max_bitrate_bps"] = v.into();
        }
        if let Some(v) = self.parse_library_search_int(&self.lib.search_year_min, "year_min")? {
            input["year_min"] = v.into();
        }
        if let Some(v) = self.parse_library_search_int(&self.lib.search_year_max, "year_max")? {
            input["year_max"] = v.into();
        }
        if let Some(v) = self.parse_library_search_uint(
            &self.lib.search_min_duration,
            "min_duration_seconds",
        )? {
            input["min_duration_seconds"] = v.into();
        }
        if let Some(v) = self.parse_library_search_uint(
            &self.lib.search_max_duration,
            "max_duration_seconds",
        )? {
            input["max_duration_seconds"] = v.into();
        }
        if let Some(dup) = self.lib.search_has_duplicate {
            input["has_duplicate"] = dup.into();
        }
        if let Some(include_nfo) = self.lib.search_include_nfo {
            input["include_nfo"] = include_nfo.into();
        }
        if !self.lib.search_sort_field.trim().is_empty() || self.lib.search_sort_desc {
            let field = self.library_search_sort_field();
            let dir = if self.lib.search_sort_desc { "desc" } else { "asc" };
            input["sort"] = serde_json::json!([{"field": field, "direction": dir}]);
        }
        if let Some(v) = self.parse_library_search_uint(&self.lib.search_limit, "limit")? {
            input["limit"] = v.into();
        }
        if let Some(v) = self.parse_library_search_uint(&self.lib.search_offset, "offset")? {
            input["offset"] = v.into();
        }
        Ok(input)
    }
    fn run_library_search_ui(&mut self, saved: Option<String>) -> R<()> {
        let mut input = if let Some(ref name) = saved {
            let mut obj = serde_json::json!({
                "action": "search",
                "saved": name,
            });
            if !self.lib.search_sort_field.trim().is_empty() || self.lib.search_sort_desc {
                let field = self.library_search_sort_field();
                let dir = if self.lib.search_sort_desc { "desc" } else { "asc" };
                obj["sort"] = serde_json::json!([{"field": field, "direction": dir}]);
            }
            if let Some(v) = self.parse_library_search_uint(&self.lib.search_limit, "limit")? {
                obj["limit"] = v.into();
            }
            if let Some(v) = self.parse_library_search_uint(&self.lib.search_offset, "offset")? {
                obj["offset"] = v.into();
            }
            obj
        } else {
            let mut obj = self.build_library_search_query_payload()?;
            obj["action"] = "search".into();
            obj
        };
        if let Some(root) = self.library_catalog_root() {
            input["root"] = root.display().to_string().into();
        }
        if let Some(workers) = self.parse_library_search_uint(&self.lib.search_workers, "workers")? {
            input["workers"] = workers.into();
        }
        self.lib.search_json =
            crate::engine_cli::gui_operation("library_search", &input.to_string())?;
        self.lib.search_view = true;
        self.lib.search_active_saved = saved.clone();
        if saved.is_some() {
            self.lib.search_include_nfo = self
                .lib
                .search_json
                .get("query")
                .and_then(|q| q.get("include_nfo"))
                .and_then(serde_json::Value::as_bool);
        }
        let matched = self.lib.search_json["matched"].as_u64().unwrap_or(0);
        let nfo_errs = self.lib.search_json["nfo_errors"]
            .as_array()
            .map(Vec::len)
            .unwrap_or(0);
        let nfo_suffix = if nfo_errs > 0 {
            format!(" ({nfo_errs} malformed NFO skipped)")
        } else {
            String::new()
        };
        if let Some(name) = saved {
            self.lib.note = format!("{matched} match(es) for saved search {name:?}.{nfo_suffix}");
        } else {
            let query = self.lib.search_query.trim();
            let filters = self.library_search_filter_count();
            if !query.is_empty() && filters == 0 {
                self.lib.note = format!(
                    "{matched} match(es) for {query:?}. The index updates incrementally on every search.{nfo_suffix}"
                );
            } else if !query.is_empty() {
                self.lib.note = format!(
                    "{matched} match(es) for {query:?} with {filters} filter(s).{nfo_suffix}"
                );
            } else {
                self.lib.note = format!("{matched} match(es) with {filters} filter(s).{nfo_suffix}");
            }
        }
        Ok(())
    }
    fn refresh_library_saved_searches(&mut self) -> R<()> {
        let report = crate::engine_cli::gui_operation(
            "library_search",
            &serde_json::json!({ "action": "list_saved" }).to_string(),
        )?;
        self.lib.search_saved_list = report["searches"]
            .as_array()
            .cloned()
            .unwrap_or_default();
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
        if k == "subtitles" {
            self.page = Page::Operations;
            self.operation_action("op:kind:subtitle_search")?;
            return self.operation_action("op:subtitle:library");
        }
        if k == "versions" {
            self.page = Page::Operations;
            self.operation_action("op:kind:media_version_grouping")?;
            if !self.operation.running && !self.operation.field("root").is_empty() {
                self.operation.action = "list";
                self.operation_action("op:execute")?;
            }
            return Ok(());
        }
        if k == "credits-search" {
            self.page = Page::Operations;
            self.operation_action("op:kind:actor_director_tag_search")?;
            return Ok(());
        }
        if k == "playlists" {
            self.page = Page::Operations;
            return self.operation_action("op:kind:library_playlists");
        }
        if k == "watch" {
            self.page = Page::Operations;
            return self.operation_action("op:kind:watch_state");
        }
        if let Some(action) = k.strip_prefix("radio-") {
            return self.radio_action(action);
        }
        if self.lib.radio.visible && k.starts_with("edit:radio-") {
            if k=="edit:radio-source" {self.lib.radio.selected=None;}
            self.lib.field = k[5..].into();
            self.all = true;
            return Ok(());
        }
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
        if self.lib.convert_view && k.starts_with("convert-profile:") {
            return self.profile_action(&k["convert-profile:".len()..]);
        }
        if k == "convert" || k.starts_with("convert-") {
            match k {
                "convert" => {
                    self.open_converter_with(None);
                }
                "convert-back" => {
                    self.lib.convert_view = false;
                    self.lib.field.clear();
                    self.lib.note.clear();
                }
                "convert-pick-file" => {
                    if let Some(p) =
                        pick(self.win, false, "Select a video or audio file to convert")
                    {
                        self.lib.convert_src = p.display().to_string();
                        self.sync_convert_output();
                        self.lib.note = "Source selected. Choose options and click Convert now.".into();
                    }
                }
                "convert-pick-folder" => {
                    if let Some(p) = pick(self.win, true, "Select a folder for batch conversion") {
                        self.lib.convert_src = p.display().to_string();
                        self.sync_convert_output();
                        self.lib.note =
                            "Batch folder selected. All supported media inside will be converted."
                                .into();
                    }
                }
                "convert-mode:lossless" => {
                    self.lib.convert_lossless = true;
                    self.lib.convert_height = 0;
                }
                "convert-mode:ai" => {
                    self.lib.convert_lossless = false;
                }
                "convert-track-prev" => {
                    self.lib.convert_audio_track = self.lib.convert_audio_track.saturating_sub(1);
                }
                "convert-track-next" => {
                    self.lib.convert_audio_track = (self.lib.convert_audio_track + 1).min(15);
                }
                "convert-workers-dec" => {
                    let configured = self
                        .studio_settings
                        .get_int("compute.parallel_encodes")
                        .unwrap_or(0)
                        .max(0) as usize;
                    let effective = crate::conversion_resources::Profile::current(
                        crate::memory_budget::shared_config(),
                    )
                    .workers;
                    let next = if configured == 0 {
                        effective.saturating_sub(1).max(1)
                    } else {
                        configured.saturating_sub(1).max(1)
                    };
                    self.apply_studio_json_setting("compute.parallel_encodes", &next.to_string())?;
                }
                "convert-workers-inc" => {
                    let configured = self
                        .studio_settings
                        .get_int("compute.parallel_encodes")
                        .unwrap_or(0)
                        .max(0) as usize;
                    let effective = crate::conversion_resources::Profile::current(
                        crate::memory_budget::shared_config(),
                    )
                    .workers;
                    let next = if configured == 0 {
                        effective.saturating_add(1)
                    } else {
                        configured.saturating_add(1)
                    };
                    self.apply_studio_json_setting("compute.parallel_encodes", &next.to_string())?;
                }
                "convert-run" => {
                    if self.lib.profiles.open {
                        return self.start_profile_job(false);
                    }
                    if self.lib.convert_job.is_some() {
                        return Err("A conversion is already running.".into());
                    }
                    let src_text = self.lib.convert_src.trim().to_owned();
                    let out_text = self.lib.convert_out.trim().to_owned();
                    if src_text.is_empty() || out_text.is_empty() {
                        return Err("Choose both a source path and an output path first.".into());
                    }
                    let src = PathBuf::from(&src_text);
                    let out = PathBuf::from(&out_text);
                    let fmt = crate::file_convert::TargetFormat::ALL[self
                        .lib
                        .convert_format
                        .min(crate::file_convert::TargetFormat::ALL.len() - 1)];
                    crate::engine_cli::sync_memory_budget_settings()?;
                    let mut req = crate::file_convert::ConvertRequest::new(src.clone(), out.clone());
                    req.lossless = self.lib.convert_lossless && !fmt.is_audio_only();
                    req.height = if req.lossless { 0 } else { self.lib.convert_height };
                    req.upscale_mode = Some(
                        match self.lib.convert_upscale_mode {
                            1 => "fast",
                            2 => "temporal_ai",
                            3 => "deep_ai",
                            _ => "auto",
                        }
                        .to_owned(),
                    );
                    req.bit_depth = if self.lib.convert_bit_depth >= 24 { 24 } else { 16 };
                    req.audio_bitrate_kbps = if self.lib.convert_aac_kbps >= 128 {
                        self.lib.convert_aac_kbps
                    } else {
                        256
                    };
                    req.audio_track = Some(self.lib.convert_audio_track);
                    req.loudness_lufs = match self.lib.convert_loudness {
                        1 => Some(-16.0),
                        2 => Some(-23.0),
                        _ => None,
                    };
                    req.audio_restore = match self.lib.convert_restore {
                        1 => crate::file_convert::AudioRestorePreset::Broadcast,
                        2 => crate::file_convert::AudioRestorePreset::VinylTape,
                        _ => crate::file_convert::AudioRestorePreset::Off,
                    };
                    req.split_chapters = self.lib.convert_split_chapters;
                    req.quality = self.cfg.quality;
                    let (tx, rx) = mpsc::channel();
                    self.lib.convert_job = Some(rx);
                    self.lib.convert_pct = 0.0;
                    self.lib.note = format!("Starting conversion · {} resources", req.resources.mode.label());
                    thread::spawn(move || {
                        let res = if src.is_dir() {
                            let tx_p = tx.clone();
                            crate::file_convert::convert_batch(&src, &out, fmt, &req, move |f, msg| {
                                let _ = tx_p.send(ConvertEvent::Progress(f, msg));
                                Ok(())
                            })
                            .map(|rep| crate::save_locations::format_batch_receipt(&rep))
                        } else {
                            let tx_p = tx.clone();
                            crate::file_convert::convert_file(&req, move |f| {
                                let _ = tx_p.send(ConvertEvent::Progress(
                                    f,
                                    format!("Converting… {:.0}%", f * 100.0),
                                ));
                                Ok(())
                            })
                        };
                        let _ = tx.send(ConvertEvent::Done(res));
                    });
                }
                _ if k.starts_with("convert-fmt:") => {
                    if let Ok(idx) = k["convert-fmt:".len()..].parse::<usize>() {
                        if idx < crate::file_convert::TargetFormat::ALL.len() {
                            self.lib.convert_format = idx;
                            self.sync_convert_output();
                        }
                    }
                }
                _ if k.starts_with("convert-res:") => {
                    if let Ok(h) = k["convert-res:".len()..].parse::<u32>() {
                        self.lib.convert_height = h;
                        if h > 0 {
                            self.lib.convert_lossless = false;
                        }
                    }
                }
                _ if k.starts_with("convert-tier:") => {
                    if let Ok(tier) = k["convert-tier:".len()..].parse::<usize>() {
                        self.lib.convert_upscale_mode = tier.min(3);
                    }
                }
                _ if k.starts_with("convert-bits:") => {
                    if let Ok(b) = k["convert-bits:".len()..].parse::<u16>() {
                        self.lib.convert_bit_depth = if b >= 24 { 24 } else { 16 };
                    }
                }
                _ if k.starts_with("convert-aac:") => {
                    if let Ok(kbps) = k["convert-aac:".len()..].parse::<u32>() {
                        self.lib.convert_aac_kbps = kbps.clamp(128, 320);
                    }
                }
                _ if k.starts_with("convert-lufs:") => {
                    if let Ok(mode) = k["convert-lufs:".len()..].parse::<usize>() {
                        self.lib.convert_loudness = mode.min(2);
                    }
                }
                _ if k.starts_with("convert-restore:") => {
                    if let Ok(mode) = k["convert-restore:".len()..].parse::<usize>() {
                        self.lib.convert_restore = mode.min(2);
                    }
                }
                "convert-split-chapters" => {
                    self.lib.convert_split_chapters = !self.lib.convert_split_chapters;
                }
                _ => {}
            }
            return Ok(());
        }
        if self.lib.convert_view && (matches!(k, "edit:convert-src" | "edit:convert-out")
            || k.strip_prefix("edit:").is_some_and(|key| self.lib.profiles.fields.contains_key(key))) {
            self.lib.field = k[5..].into();
            self.all = true;
            return Ok(());
        }
        if k == "stream" || k.starts_with("stream-") {
            match k {
                "stream" => {
                    self.open_stream_capture();
                }
                "stream-back" => {
                    self.lib.stream_view = false;
                    self.lib.field.clear();
                    self.lib.note.clear();
                }
                "stream-pick-out" => {
                    if let Some(p) = pick(self.win, true, "Select destination library folder") {
                        self.lib.stream_out = p.display().to_string();
                    }
                }
                "stream-split" => {
                    self.lib.stream_episode_split = !self.lib.stream_episode_split;
                }
                "stream-stop" => {
                    self.lib.stream_stop.store(true, Ordering::Relaxed);
                    self.lib.note = "Stopping stream capture cleanly…".into();
                }
                "stream-run" => {
                    if self.lib.stream_job.is_some() {
                        return Err("A stream capture is already running.".into());
                    }
                    let url = self.lib.stream_url.trim().to_owned();
                    let out_str = self.lib.stream_out.trim().to_owned();
                    let title = self.lib.stream_title.trim().to_owned();
                    if url.is_empty() {
                        return Err("Enter an HLS, MPEG-DASH, RTSP, or MPEG-TS stream URL first.".into());
                    }
                    let _ = disc_library::stream_ingest::StreamProtocol::detect(&url)?;
                    let lib_root = if out_str.is_empty() {
                        PathBuf::from(&self.cfg.dest)
                    } else {
                        PathBuf::from(&out_str)
                    };
                    if lib_root.as_os_str().is_empty() {
                        return Err("Choose a destination library folder first.".into());
                    }
                    let mut cfg = disc_library::stream_ingest::StreamIngestConfig::new(
                        lib_root,
                        if title.is_empty() {
                            "Stream Capture".to_owned()
                        } else {
                            title
                        },
                    );
                    cfg.max_height = (self.lib.stream_max_height > 0).then_some(self.lib.stream_max_height);
                    cfg.episode_auto_split = self.lib.stream_episode_split;
                    let stop = Arc::new(AtomicBool::new(false));
                    self.lib.stream_stop = stop.clone();
                    self.lib.stream_segments = 0;
                    self.lib.stream_bytes = 0;
                    self.lib.stream_episodes = 0;
                    self.lib.stream_outputs.clear();
                    let (tx, rx) = mpsc::channel();
                    self.lib.stream_job = Some(rx);
                    self.lib.note = "Starting direct stream capture…".into();
                    thread::spawn(move || {
                        let tx_p = tx.clone();
                        let res = disc_library::stream_ingest::capture_stream_with_progress(
                            &url,
                            &cfg,
                            &stop,
                            move |p| {
                                let _ = tx_p.send(StreamUiEvent::Progress {
                                    segments: p.segments_captured,
                                    bytes: p.bytes_written,
                                    episodes: p.episodes_split,
                                    note: p.note.clone(),
                                });
                            },
                        );
                        let _ = tx.send(StreamUiEvent::Done(res));
                    });
                }
                _ if k.starts_with("stream-tab:") => {
                    if let Ok(tab) = k["stream-tab:".len()..].parse::<usize>() {
                        self.lib.stream_tab = tab.min(3);
                        self.lib.field.clear();
                    }
                }
                _ if k.starts_with("stream-res:") => {
                    if let Ok(h) = k["stream-res:".len()..].parse::<u32>() {
                        self.lib.stream_max_height = h;
                    }
                }
                _ if k.starts_with("stream-sched-dur:") => {
                    if let Ok(secs) = k["stream-sched-dur:".len()..].parse::<u64>() {
                        self.lib.stream_sched_dur_secs = secs.max(15);
                    }
                }
                _ if k.starts_with("stream-sched-recur:") => {
                    if let Ok(idx) = k["stream-sched-recur:".len()..].parse::<usize>() {
                        self.lib.stream_sched_recur = idx.min(2);
                    }
                }
                "stream-sched-add" => {
                    let url = self.lib.stream_url.trim().to_owned();
                    if url.is_empty() {
                        return Err("Enter a stream URL before scheduling.".into());
                    }
                    let _ = disc_library::stream_ingest::StreamProtocol::detect(&url)?;
                    let lib_root = if self.lib.stream_out.trim().is_empty() {
                        PathBuf::from(&self.cfg.dest)
                    } else {
                        PathBuf::from(self.lib.stream_out.trim())
                    };
                    let now = disc_library::stream_ingest::now_epoch_secs();
                    let sched_path = disc_library::stream_ingest::default_schedule_path(&home());
                    let mut sched = disc_library::stream_ingest::RecordingSchedule::load(&sched_path)?;
                    let id = format!("sched-{now}-{}", sched.entries.len() + 1);
                    let name = if self.lib.stream_title.trim().is_empty() {
                        "Scheduled Capture".to_owned()
                    } else {
                        self.lib.stream_title.trim().to_owned()
                    };
                    let recurrence = match self.lib.stream_sched_recur {
                        1 => disc_library::stream_ingest::ScheduleRecurrence::Daily,
                        2 => disc_library::stream_ingest::ScheduleRecurrence::Weekly,
                        _ => disc_library::stream_ingest::ScheduleRecurrence::Once,
                    };
                    sched.add(
                        disc_library::stream_ingest::ScheduleEntry {
                            id: id.clone(),
                            name,
                            url,
                            library_root: lib_root,
                            start_epoch_secs: now.saturating_add(60),
                            duration_secs: self.lib.stream_sched_dur_secs.max(60),
                            recurrence,
                            status: disc_library::stream_ingest::ScheduleStatus::Pending,
                            last_run_epoch_secs: None,
                            output_files: Vec::new(),
                            last_error: None,
                        },
                        true,
                    )?;
                    sched.save(&sched_path)?;
                    if let Some(ref worker) = self.stream_scheduler {
                        worker.trigger_now();
                    }
                    self.lib.note = format!("Scheduled {id} (starts in 60s).");
                }
                "stream-sched-run-due" => {
                    let sched_path = disc_library::stream_ingest::default_schedule_path(&home());
                    let now = disc_library::stream_ingest::now_epoch_secs();
                    let stop = AtomicBool::new(false);
                    let outcomes = disc_library::stream_ingest::RecordingSchedule::execute_due_persisted(
                        &sched_path,
                        now,
                        Duration::from_secs(15),
                        &stop,
                    )?;
                    self.lib.note = format!("Processed {} due scheduled capture(s).", outcomes.len());
                }
                _ if k.starts_with("stream-sched-cancel:") => {
                    let id = &k["stream-sched-cancel:".len()..];
                    let sched_path = disc_library::stream_ingest::default_schedule_path(&home());
                    let mut sched = disc_library::stream_ingest::RecordingSchedule::load(&sched_path)?;
                    if sched.cancel(id) {
                        sched.save(&sched_path)?;
                        self.lib.note = format!("Cancelled schedule {id}.");
                    }
                }
                _ if k.starts_with("stream-radio-pick:") => {
                    let id = &k["stream-radio-pick:".len()..];
                    let cat_path = disc_library::stream_ingest::default_catalog_path(&home());
                    let cat = disc_library::stream_ingest::RadioCatalog::load_or_default(&cat_path)?;
                    if let Some(st) = cat.stations.iter().find(|s| s.id == id) {
                        self.lib.stream_url = st.stream_url.clone();
                        self.lib.stream_title = st.name.clone();
                        self.lib.stream_tab = 0;
                        self.lib.note = format!("Loaded radio station: {} ({} kbps).", st.name, st.bitrate_kbps);
                    }
                }
                "stream-wish-add" => {
                    let artist = self.lib.stream_wish_artist.trim().to_owned();
                    let title = self.lib.stream_wish_title.trim().to_owned();
                    if artist.is_empty() && title.is_empty() {
                        return Err("Enter an artist or track title for the wishlist.".into());
                    }
                    let wl_path = disc_library::stream_ingest::default_wishlist_path(&home());
                    let mut wl = disc_library::stream_ingest::CaptureWishlist::load(&wl_path)?;
                    let id = format!(
                        "wish-{}-{}",
                        disc_library::stream_ingest::now_epoch_secs(),
                        wl.items.len() + 1
                    );
                    wl.add(disc_library::stream_ingest::WishlistItem {
                        id: id.clone(),
                        artist,
                        title,
                        genre: String::new(),
                        min_bitrate_kbps: 128,
                        status: disc_library::stream_ingest::WishlistStatus::Pending,
                        matched_path: None,
                        matched_epoch_secs: None,
                    })?;
                    wl.save(&wl_path)?;
                    self.lib.stream_wish_artist.clear();
                    self.lib.stream_wish_title.clear();
                    self.lib.note = format!("Added wishlist item {id}.");
                }
                _ if k.starts_with("stream-wish-rm:") => {
                    let id = &k["stream-wish-rm:".len()..];
                    let wl_path = disc_library::stream_ingest::default_wishlist_path(&home());
                    let mut wl = disc_library::stream_ingest::CaptureWishlist::load(&wl_path)?;
                    if wl.remove(id) {
                        wl.save(&wl_path)?;
                        self.lib.note = format!("Removed wishlist item {id}.");
                    }
                }
                "stream-pod-sub" => {
                    let feed_url = self.lib.stream_url.trim().to_owned();
                    if feed_url.is_empty() {
                        return Err("Enter a podcast RSS or Atom feed URL first.".into());
                    }
                    let lib_root = if self.lib.stream_out.trim().is_empty() {
                        PathBuf::from(&self.cfg.dest)
                    } else {
                        PathBuf::from(self.lib.stream_out.trim())
                    };
                    let subs_path = disc_library::stream_ingest::default_subscriptions_path(&home());
                    let mut subs = disc_library::stream_ingest::PodcastSubscriptions::load(&subs_path)?;
                    let id = format!(
                        "pod-{}-{}",
                        disc_library::stream_ingest::now_epoch_secs(),
                        subs.subscriptions.len() + 1
                    );
                    let title = if self.lib.stream_title.trim().is_empty() {
                        id.clone()
                    } else {
                        self.lib.stream_title.trim().to_owned()
                    };
                    subs.subscribe(disc_library::stream_ingest::PodcastSubscription {
                        id: id.clone(),
                        title: title.clone(),
                        feed_url,
                        library_root: lib_root,
                        auto_download: true,
                        max_episodes_per_sync: 5,
                        sync_interval_secs: 3600,
                        seen_enclosures: Vec::new(),
                        last_sync_epoch_secs: None,
                    })?;
                    subs.save(&subs_path)?;
                    self.lib.note = format!("Subscribed to podcast {title}.");
                }
                "stream-pod-sync" => {
                    let subs_path = disc_library::stream_ingest::default_subscriptions_path(&home());
                    let wl_path = disc_library::stream_ingest::default_wishlist_path(&home());
                    let mut subs = disc_library::stream_ingest::PodcastSubscriptions::load(&subs_path)?;
                    let stop = AtomicBool::new(false);
                    let now = disc_library::stream_ingest::now_epoch_secs();
                    let ids: Vec<String> = subs.subscriptions.iter().map(|s| s.id.clone()).collect();
                    let mut captured = 0usize;
                    for id in ids {
                        if let Ok(s) = subs.sync_one(
                            &id,
                            now,
                            Duration::from_secs(15),
                            &stop,
                            Some(&wl_path),
                        ) {
                            captured += s.episodes_captured;
                        }
                    }
                    subs.save(&subs_path)?;
                    self.lib.note = format!("Podcast sync finished ({captured} new episode(s)).");
                }
                _ if k.starts_with("stream-pod-rm:") => {
                    let id = &k["stream-pod-rm:".len()..];
                    let subs_path = disc_library::stream_ingest::default_subscriptions_path(&home());
                    let mut subs = disc_library::stream_ingest::PodcastSubscriptions::load(&subs_path)?;
                    if subs.unsubscribe(id) {
                        subs.save(&subs_path)?;
                        self.lib.note = format!("Unsubscribed podcast {id}.");
                    }
                }
                _ => {}
            }
            return Ok(());
        }
        if self.lib.stream_view
            && matches!(
                k,
                "edit:stream-url"
                    | "edit:stream-title"
                    | "edit:stream-out"
                    | "edit:stream-radio-q"
                    | "edit:stream-wish-artist"
                    | "edit:stream-wish-title"
            )
        {
            self.lib.field = k[5..].into();
            self.all = true;
            return Ok(());
        }
        if k == "resync" || k.starts_with("resync-") {
            match k {
                "resync" => {
                    self.open_audio_resync(None);
                }
                "resync-back" => {
                    self.lib.resync_view = false;
                    self.lib.field.clear();
                    self.lib.note.clear();
                }
                "resync-pick-src" => {
                    if let Some(p) = pick(self.win, false, "Select an MP4 movie to resync") {
                        self.lib.resync_src = p.display().to_string();
                        if let Ok(diag) = crate::media_pipeline::audio_sync::analyze_mp4_sync(&p) {
                            self.lib.note = diag.note;
                        } else {
                            self.lib.note = "MP4 selected. Choose offset or Auto-Sync against a reference.".into();
                        }
                    }
                }
                "resync-pick-ref" => {
                    if let Some(p) = pick(
                        self.win,
                        false,
                        "Select reference audio/video (.mp4, .mpg, .vob, .ac3, .wav)",
                    ) {
                        self.lib.resync_ref = p.display().to_string();
                        self.lib.note =
                            "Reference selected. Click Auto-Sync to measure exact offset via GCC-PHAT.".into();
                    }
                }
                "resync-inplace" => {
                    self.lib.resync_in_place = !self.lib.resync_in_place;
                }
                "resync-check" => {
                    let src_str = self.lib.resync_src.trim();
                    if src_str.is_empty() {
                        return Err("Select an MP4 file first.".into());
                    }
                    let diag = crate::media_pipeline::audio_sync::analyze_mp4_sync(
                        std::path::Path::new(src_str),
                    )?;
                    self.lib.note = format!(
                        "{} frames ({:.1} fps{}) · {}",
                        diag.video_frames,
                        diag.video_fps,
                        if diag.video_vfr { " VFR" } else { "" },
                        diag.note
                    );
                }
                "resync-auto" => {
                    if self.lib.resync_job.is_some() {
                        return Err("An audio resync job is already running.".into());
                    }
                    let src_str = self.lib.resync_src.trim().to_owned();
                    let ref_str = self.lib.resync_ref.trim().to_owned();
                    if src_str.is_empty() || ref_str.is_empty() {
                        return Err("Pick both a target MP4 and a reference file for Auto-Sync.".into());
                    }
                    let src = PathBuf::from(&src_str);
                    let rpath = PathBuf::from(&ref_str);
                    let out = if self.lib.resync_in_place {
                        src.clone()
                    } else {
                        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("movie");
                        src.with_file_name(format!("{stem}-synced.mp4"))
                    };
                    let (tx, rx) = mpsc::channel();
                    self.lib.resync_job = Some(rx);
                    self.lib.resync_pct = 0.0;
                    self.lib.note = "Running GCC-PHAT waveform auto-sync…".into();
                    thread::spawn(move || {
                        let tx_p = tx.clone();
                        let res = crate::media_pipeline::audio_sync::auto_resync_mp4_from_reference(
                            &src,
                            &rpath,
                            &out,
                            true,
                            move |p| {
                                let _ = tx_p.send(ConvertEvent::Progress(
                                    p,
                                    format!("Auto-syncing losslessly… {:.0}%", p * 100.0),
                                ));
                                Ok(())
                            },
                        )
                        .map(|(est, _)| format!("{} -> {}", est.summary, out.display()));
                        let _ = tx.send(ConvertEvent::Done(res));
                    });
                }
                "resync-run" => {
                    if self.lib.resync_job.is_some() {
                        return Err("An audio resync job is already running.".into());
                    }
                    let src_str = self.lib.resync_src.trim().to_owned();
                    if src_str.is_empty() {
                        return Err("Select an MP4 file first.".into());
                    }
                    let src = PathBuf::from(&src_str);
                    let out = if self.lib.resync_in_place {
                        src.clone()
                    } else {
                        let stem = src.file_stem().and_then(|s| s.to_str()).unwrap_or("movie");
                        src.with_file_name(format!("{stem}-synced.mp4"))
                    };
                    let speed_ratio = match self.lib.resync_speed_preset {
                        1 => 1001.0 / 1000.0,
                        2 => 1000.0 / 1001.0,
                        3 => 25.0 / (24_000.0 / 1001.0),
                        _ => 1.0,
                    };
                    let opts = crate::media_pipeline::audio_sync::ResyncOptions {
                        offset_ms: self.lib.resync_offset_ms,
                        video_speed_ratio: speed_ratio,
                        audio_track: None,
                    };
                    let (tx, rx) = mpsc::channel();
                    self.lib.resync_job = Some(rx);
                    self.lib.resync_pct = 0.0;
                    self.lib.note = "Resyncing MP4 losslessly…".into();
                    thread::spawn(move || {
                        let tx_p = tx.clone();
                        let res = crate::media_pipeline::audio_sync::resync_mp4_audio(
                            &src,
                            &out,
                            &opts,
                            move |p| {
                                let _ = tx_p.send(ConvertEvent::Progress(
                                    p,
                                    format!("Copying video & syncing audio… {:.0}%", p * 100.0),
                                ));
                                Ok(())
                            },
                        )
                        .map(|rep| {
                            format!(
                                "Shifted {:+} ms (speed {:.4}×, {} silent AC-3 frames added, {} trimmed) -> {}",
                                rep.offset_ms,
                                rep.video_speed_ratio,
                                rep.silent_ac3_frames_added,
                                rep.leading_frames_trimmed,
                                rep.output
                            )
                        });
                        let _ = tx.send(ConvertEvent::Done(res));
                    });
                }
                "resync-reset" => {
                    self.lib.resync_offset_ms = 0;
                    self.lib.resync_speed_preset = 0;
                }
                _ if k.starts_with("resync-nudge:") => {
                    if let Ok(delta) = k["resync-nudge:".len()..].parse::<i64>() {
                        self.lib.resync_offset_ms =
                            (self.lib.resync_offset_ms + delta).clamp(-60_000, 60_000);
                    }
                }
                _ if k.starts_with("resync-speed:") => {
                    if let Ok(idx) = k["resync-speed:".len()..].parse::<usize>() {
                        self.lib.resync_speed_preset = idx.min(3);
                    }
                }
                _ => {}
            }
            return Ok(());
        }
        if self.lib.resync_view && matches!(k, "edit:resync-src" | "edit:resync-ref") {
            self.lib.field = k[5..].into();
            self.all = true;
            return Ok(());
        }
        if k == "library" || k.starts_with("library-") {
            match k {
                "library-back" => {
                    self.lib.library_view = false;
                    self.lib.field.clear();
                    self.lib.pos = 0;
                    self.lib.note.clear();
                    self.lib.search_view = false;
                    self.lib.search_filters_open = false;
                    self.lib.search_saved_open = false;
                    self.lib.search_json = DiscPlan::Null;
                    self.lib.search_query.clear();
                    self.lib.search_active_saved = None;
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
                "library-search" => {
                    let query = self.lib.search_query.trim().to_owned();
                    self.lib.pos = 0;
                    if query.is_empty() && self.library_search_filter_count() == 0 {
                        self.lib.search_view = false;
                        self.lib.search_active_saved = None;
                        self.lib.search_json = DiscPlan::Null;
                        self.lib.note = "Search cleared. Showing the catalog.".into();
                        return Ok(());
                    }
                    self.run_library_search_ui(None)?;
                }
                "library-search-clear" => {
                    self.clear_library_search_filters();
                    self.lib.search_query.clear();
                    self.lib.search_view = false;
                    self.lib.search_filters_open = false;
                    self.lib.search_saved_open = false;
                    self.lib.search_active_saved = None;
                    self.lib.search_json = DiscPlan::Null;
                    self.lib.pos = 0;
                    self.lib.note = "Search and filters cleared. Showing the catalog.".into();
                }
                "library-filters" => {
                    self.lib.search_saved_open = false;
                    self.lib.search_filters_open = !self.lib.search_filters_open;
                    self.lib.field.clear();
                }
                "library-filters-close" => {
                    self.lib.search_filters_open = false;
                    self.lib.field.clear();
                }
                "library-filters-page-credits" => {
                    self.lib.search_filters_page = 0;
                    self.lib.field.clear();
                }
                "library-filters-page-media" => {
                    self.lib.search_filters_page = 1;
                    self.lib.field.clear();
                }
                "library-filters-page-ranges" => {
                    self.lib.search_filters_page = 2;
                    self.lib.field.clear();
                }
                "library-filters-reset" => {
                    self.clear_library_search_filters();
                    self.lib.note = "Filters and sort reset to defaults.".into();
                }
                "library-filters-apply" => {
                    self.lib.search_filters_open = false;
                    self.lib.field.clear();
                    self.lib.pos = 0;
                    self.run_library_search_ui(None)?;
                }
                "library-filter-format-all" => {
                    self.lib.search_format.clear();
                    if self.lib.search_view && !self.lib.search_filters_open {
                        self.run_library_search_ui(None)?;
                    }
                }
                "library-filter-format-movie"
                | "library-filter-format-episode"
                | "library-filter-format-audio"
                | "library-filter-format-photo" => {
                    let fmt = k.trim_start_matches("library-filter-format-").to_owned();
                    self.lib.search_format = fmt;
                    if self.lib.search_view && !self.lib.search_filters_open {
                        self.run_library_search_ui(None)?;
                    }
                }
                "library-filter-dup" => {
                    self.lib.search_has_duplicate = match self.lib.search_has_duplicate {
                        None => Some(true),
                        Some(true) => Some(false),
                        Some(false) => None,
                    };
                    if self.lib.search_view && !self.lib.search_filters_open {
                        self.run_library_search_ui(None)?;
                    }
                }
                "library-filter-dup-any" => {
                    self.lib.search_has_duplicate = None;
                }
                "library-filter-dup-yes" => {
                    self.lib.search_has_duplicate = Some(true);
                }
                "library-filter-dup-no" => {
                    self.lib.search_has_duplicate = Some(false);
                }
                "library-filter-nfo-default" => {
                    self.lib.search_include_nfo = None;
                }
                "library-filter-nfo-on" => {
                    self.lib.search_include_nfo = Some(true);
                }
                "library-filter-nfo-off" => {
                    self.lib.search_include_nfo = Some(false);
                }
                "library-sort-field" => {
                    let fields = crate::library_search::SORT_FIELDS;
                    let current = self.library_search_sort_field();
                    let next_idx = fields
                        .iter()
                        .position(|field| *field == current.as_str())
                        .map(|idx| (idx + 1) % fields.len())
                        .unwrap_or(0);
                    self.lib.search_sort_field = fields[next_idx].to_owned();
                    if self.lib.search_view && !self.lib.search_filters_open {
                        self.run_library_search_ui(self.lib.search_active_saved.clone())?;
                    }
                }
                "library-sort-dir" => {
                    self.lib.search_sort_desc = !self.lib.search_sort_desc;
                    if self.lib.search_view && !self.lib.search_filters_open {
                        self.run_library_search_ui(self.lib.search_active_saved.clone())?;
                    }
                }
                "library-reindex" => {
                    let mut input = serde_json::json!({ "action": "reindex" });
                    if let Some(root) = self.library_catalog_root() {
                        input["root"] = root.display().to_string().into();
                    }
                    if let Some(workers) = self.parse_library_search_uint(&self.lib.search_workers, "workers")? {
                        input["workers"] = workers.into();
                    }
                    if let Some(include_nfo) = self.lib.search_include_nfo {
                        input["include_nfo"] = include_nfo.into();
                    }
                    let report = crate::engine_cli::gui_operation(
                        "library_search",
                        &input.to_string(),
                    )?;
                    let docs = report["documents"].as_u64().unwrap_or(0);
                    let workers = report["workers"].as_u64().unwrap_or(1);
                    let nfo_errs = report["nfo_errors"].as_array().map(Vec::len).unwrap_or(0);
                    let nfo_suffix = if nfo_errs > 0 {
                        format!(" ({nfo_errs} malformed NFO skipped)")
                    } else {
                        String::new()
                    };
                    self.lib.note = format!(
                        "Reindexed {docs} file(s) using {workers} worker(s).{nfo_suffix}"
                    );
                }
                "library-saved" => {
                    self.lib.search_filters_open = false;
                    self.lib.search_saved_open = !self.lib.search_saved_open;
                    self.lib.field.clear();
                    if self.lib.search_saved_open {
                        self.refresh_library_saved_searches()?;
                    }
                }
                "library-saved-close" => {
                    self.lib.search_saved_open = false;
                    self.lib.field.clear();
                }
                "library-saved-save" => {
                    let name = self.lib.search_saved_name.trim().to_owned();
                    if name.is_empty() {
                        return Err("Name the saved search first.".into());
                    }
                    let mut input = self.build_library_search_query_payload()?;
                    input["action"] = "save".into();
                    input["name"] = name.clone().into();
                    let report = crate::engine_cli::gui_operation(
                        "library_search",
                        &input.to_string(),
                    )?;
                    self.lib.search_saved_name.clear();
                    self.refresh_library_saved_searches()?;
                    let count = report["saved"].as_u64().unwrap_or(0);
                    self.lib.note = format!("Saved search {name:?} ({count} saved).");
                }
                other => {
                    if let Some(field) = other.strip_prefix("library-sort-field-") {
                        if crate::library_search::SORT_FIELDS.contains(&field) {
                            self.lib.search_sort_field = field.to_owned();
                        }
                    } else if let Some(idx_str) = other.strip_prefix("library-saved-run:") {
                        if let Ok(idx) = idx_str.parse::<usize>() {
                            if let Some(name) = self
                                .lib
                                .search_saved_list
                                .get(idx)
                                .and_then(|item| item["name"].as_str())
                                .map(str::to_owned)
                            {
                                self.lib.search_saved_open = false;
                                self.lib.field.clear();
                                self.lib.pos = 0;
                                self.run_library_search_ui(Some(name))?;
                            }
                        }
                    } else if let Some(idx_str) = other.strip_prefix("library-saved-del:") {
                        if let Ok(idx) = idx_str.parse::<usize>() {
                            if let Some(name) = self
                                .lib
                                .search_saved_list
                                .get(idx)
                                .and_then(|item| item["name"].as_str())
                                .map(str::to_owned)
                            {
                                let input = serde_json::json!({
                                    "action": "delete_saved",
                                    "name": name,
                                });
                                let report = crate::engine_cli::gui_operation(
                                    "library_search",
                                    &input.to_string(),
                                )?;
                                if self.lib.search_active_saved.as_deref() == Some(name.as_str()) {
                                    self.lib.search_active_saved = None;
                                }
                                self.refresh_library_saved_searches()?;
                                let remaining = report["saved"].as_u64().unwrap_or(0);
                                self.lib.note = format!(
                                    "Deleted saved search {name:?} ({remaining} remaining)."
                                );
                            }
                        }
                    }
                }
            }
            return Ok(());
        }
        if self.lib.library_view
            && (matches!(k, "edit:library-dest" | "prev" | "next")
                || k.starts_with("edit:library-search")
                || k.starts_with("edit:library-saved"))
        {
            if let Some(field) = k.strip_prefix("edit:") {
                self.lib.field = field.to_owned();
                self.all = true;
            } else if k == "next" {
                if self.lib.search_saved_open {
                    self.lib.search_saved_pos += 8;
                } else {
                    self.lib.pos += self.lib.rows;
                }
            } else if k == "prev" {
                if self.lib.search_saved_open {
                    self.lib.search_saved_pos = self.lib.search_saved_pos.saturating_sub(8);
                } else {
                    self.lib.pos = self.lib.pos.saturating_sub(self.lib.rows);
                }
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
        if focused {
            let caret_text = if text.is_empty() {
                String::new()
            } else if !self.all {
                let len = (w / 8 - 2).max(2) as usize;
                let keep = len.saturating_sub(1);
                text.chars()
                    .skip(text.chars().count().saturating_sub(keep))
                    .collect()
            } else {
                text.to_owned()
            };
            self.record_text_caret(
                c,
                x,
                y,
                w,
                34,
                x + 8,
                y + 5,
                (w - 14).max(20),
                22,
                &caret_text,
                14,
                false,
                false,
            );
        }
    }
    /// Compute the logical `(label_x, label_w, buttons_x)` geometry for the
    /// `"NFO files"` control group in the Library search filters popup.
    ///
    /// At small window sizes (such as the 640x480 minimum), physical font height
    /// floors at 9 px while logical coordinates shrink by `c.scale`. Measuring
    /// the rendered text width on `c` keeps the complete `"NFO files"` label
    /// visible without clipping or overlapping adjacent controls.
    fn library_filter_nfo_layout(
        c: &mut Canvas,
        dup_end_x: i32,
        right: i32,
        button_widths: &[i32],
    ) -> (i32, i32, i32) {
        const LABEL: &str = "NFO files";
        const MIN_LABEL_W: i32 = 82;
        const LABEL_GAP: i32 = 4;
        const BTN_GAP: i32 = 8;

        let label_x = dup_end_x + 18;
        let buttons_w: i32 = button_widths.iter().copied().sum::<i32>()
            + BTN_GAP * i32::try_from(button_widths.len().saturating_sub(1)).unwrap_or(0);
        let max_label_w = (right - label_x - buttons_w - LABEL_GAP).max(MIN_LABEL_W);
        let measured_px = c.text_size(LABEL, max_label_w, 13, true).0;
        let measured_logical = if c.scale > 0.0 {
            (measured_px as f32 / c.scale).ceil() as i32
        } else {
            MIN_LABEL_W
        };
        let label_w = (measured_logical + 8).clamp(MIN_LABEL_W, max_label_w);
        let buttons_x = label_x + label_w + LABEL_GAP;
        (label_x, label_w, buttons_x)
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
        if self.lib.convert_view {
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 120,
                "Universal File & Audio Converter",
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 378, t + 17, 132, 34, "lib:convert-profile:toggle",
                if self.lib.profiles.open { "File formats" } else { "Batch profiles" }, 0);
            self.btn(c, right - 236, t + 17, 130, 34, "lib:resync", "Audio Resync", 2);
            self.btn(c, right - 96, t + 17, 96, 34, "lib:convert-back", "Back", 0);
            c.txt(
                x,
                t + 58,
                span,
                if self.lib.profiles.open { "Choose a goal for one movie or a folder. Professional controls keep the same automatic options." }
                else { "Pure-Rust lossless remux, AI 1080p/2K/4K/8K upscale, 24-bit compressed FLAC/WAV & EBU R128 mastering." },
                14,
                false,
                SOFT,
            );

            c.txt(x, t + 90, span, "Source file or batch folder", 13, true, CYAN);
            let src_text = self.lib.convert_src.clone();
            self.disc_field(
                c,
                x,
                t + 112,
                span - 266,
                "convert-src",
                &src_text,
                "Pick a video/audio file (.mp4, .mkv, .m2ts, .vob, .wav, .flac) or folder…",
            );
            self.btn(
                c,
                right - 256,
                t + 112,
                120,
                34,
                "lib:convert-pick-file",
                "Pick file…",
                0,
            );
            self.btn(
                c,
                right - 128,
                t + 112,
                128,
                34,
                "lib:convert-pick-folder",
                "Pick folder…",
                0,
            );

            c.txt(x, t + 160, span, "Output file or batch folder", 13, true, CYAN);
            let out_text = self.lib.convert_out.clone();
            self.disc_field(
                c,
                x,
                t + 182,
                span,
                "convert-out",
                &out_text,
                "Output path updates automatically when you pick a target format",
            );

            if self.lib.profiles.open {
                self.profile_panel(c, x, t, span, bottom);
                return;
            }
            c.txt(x, t + 232, span, "Target format", 13, true, CYAN);
            let fmt_count = crate::file_convert::TargetFormat::ALL.len() as i32;
            let gap = 8;
            let fw = (span - gap * (fmt_count - 1)) / fmt_count;
            let cur_fmt_idx = self
                .lib
                .convert_format
                .min(crate::file_convert::TargetFormat::ALL.len() - 1);
            for (i, fmt) in crate::file_convert::TargetFormat::ALL.iter().enumerate() {
                let fx = x + i as i32 * (fw + gap);
                self.btn(
                    c,
                    fx,
                    t + 256,
                    fw,
                    36,
                    &format!("lib:convert-fmt:{i}"),
                    fmt.label(),
                    if i == cur_fmt_idx { 2 } else { 0 },
                );
            }

            let cur_fmt = crate::file_convert::TargetFormat::ALL[cur_fmt_idx];
            c.panel(x, t + 310, span, 226, 10, FIELD, LINE);
            if !cur_fmt.is_audio_only() {
                c.txt(x + 16, t + 324, span - 32, "Video conversion mode", 13, true, CYAN);
                self.btn(
                    c,
                    x + 16,
                    t + 348,
                    250,
                    34,
                    "lib:convert-mode:lossless",
                    "Lossless remux (Bit-exact)",
                    if self.lib.convert_lossless { 2 } else { 0 },
                );
                self.btn(
                    c,
                    x + 276,
                    t + 348,
                    240,
                    34,
                    "lib:convert-mode:ai",
                    "AI upscale & restore",
                    if !self.lib.convert_lossless { 2 } else { 0 },
                );

                c.txt(
                    x + 16,
                    t + 396,
                    span - 32,
                    "Resolution floor (never downgrades higher-resolution sources)",
                    13,
                    true,
                    CYAN,
                );
                for (i, &(h_val, lbl)) in [
                    (0u32, "Source"),
                    (1080, "1080p"),
                    (1440, "2K (1440p)"),
                    (2160, "4K (2160p)"),
                    (4320, "8K (4320p)"),
                ]
                .iter()
                .enumerate()
                {
                    let selected = !self.lib.convert_lossless && self.lib.convert_height == h_val;
                    self.btn(
                        c,
                        x + 16 + i as i32 * 138,
                        t + 420,
                        128,
                        34,
                        &format!("lib:convert-res:{h_val}"),
                        lbl,
                        if selected { 2 } else { 0 },
                    );
                }

                c.txt(x + 16, t + 468, span - 32, "AI enhancement tier", 13, true, CYAN);
                for (i, lbl) in ["Auto", "Fast", "Temporal AI", "Max AI"]
                    .iter()
                    .enumerate()
                {
                    self.btn(
                        c,
                        x + 16 + i as i32 * 174,
                        t + 492,
                        164,
                        34,
                        &format!("lib:convert-tier:{i}"),
                        lbl,
                        if self.lib.convert_upscale_mode == i { 2 } else { 0 },
                    );
                }
            } else {
                let bits = if self.lib.convert_bit_depth >= 24 { 24 } else { 16 };
                let aac_kbps = if self.lib.convert_aac_kbps >= 128 {
                    self.lib.convert_aac_kbps
                } else {
                    256
                };
                c.txt(x + 16, t + 324, span - 32, "Audio precision & bitrate", 13, true, CYAN);
                self.btn(
                    c,
                    x + 16,
                    t + 348,
                    136,
                    34,
                    "lib:convert-bits:16",
                    "16-bit CD",
                    if bits == 16 { 2 } else { 0 },
                );
                self.btn(
                    c,
                    x + 162,
                    t + 348,
                    150,
                    34,
                    "lib:convert-bits:24",
                    "24-bit Hi-Res",
                    if bits == 24 { 2 } else { 0 },
                );
                for (i, &kbps) in [192u32, 256, 320].iter().enumerate() {
                    self.btn(
                        c,
                        x + 332 + i as i32 * 112,
                        t + 348,
                        104,
                        34,
                        &format!("lib:convert-aac:{kbps}"),
                        &format!("AAC {kbps}k"),
                        if aac_kbps == kbps { 2 } else { 0 },
                    );
                }
                self.btn(
                    c,
                    x + 674,
                    t + 348,
                    214,
                    34,
                    "lib:convert-split-chapters",
                    if self.lib.convert_split_chapters {
                        "Split by chapters · On"
                    } else {
                        "Split by chapters · Off"
                    },
                    if self.lib.convert_split_chapters { 2 } else { 0 },
                );

                c.txt(
                    x + 16,
                    t + 396,
                    span - 32,
                    "Broadcast EBU R128 loudness mastering (-1 dBTP true-peak limiter)",
                    13,
                    true,
                    CYAN,
                );
                for (i, lbl) in [
                    "Original (Bit-exact)",
                    "-16 LUFS Streaming",
                    "-23 LUFS Broadcast",
                ]
                .iter()
                .enumerate()
                {
                    self.btn(
                        c,
                        x + 16 + i as i32 * 218,
                        t + 420,
                        208,
                        34,
                        &format!("lib:convert-lufs:{i}"),
                        lbl,
                        if self.lib.convert_loudness == i { 2 } else { 0 },
                    );
                }

                c.txt(
                    x + 16,
                    t + 468,
                    195,
                    "Source audio / sub track",
                    13,
                    true,
                    CYAN,
                );
                self.btn(c, x + 16, t + 492, 42, 32, "lib:convert-track-prev", "-", 0);
                c.txt(
                    x + 66,
                    t + 498,
                    82,
                    &format!("Track {}", self.lib.convert_audio_track + 1),
                    15,
                    true,
                    WHITE,
                );
                self.btn(c, x + 154, t + 492, 42, 32, "lib:convert-track-next", "+", 0);

                c.txt(
                    x + 216,
                    t + 468,
                    span - 232,
                    "5-stage audio restoration (de-click · de-hum · Wiener denoise)",
                    13,
                    true,
                    CYAN,
                );
                for (i, (w_btn, lbl)) in [
                    (140i32, "Restore: Off"),
                    (164, "Broadcast Clean"),
                    (156, "Vinyl / Tape"),
                ]
                .iter()
                .enumerate()
                {
                    let bx = match i {
                        0 => x + 216,
                        1 => x + 366,
                        _ => x + 540,
                    };
                    self.btn(
                        c,
                        bx,
                        t + 492,
                        *w_btn,
                        32,
                        &format!("lib:convert-restore:{i}"),
                        lbl,
                        if self.lib.convert_restore == i { 2 } else { 0 },
                    );
                }
            }

            c.panel(x, t + 544, span, 8, 4, FIELD, LINE);
            if self.lib.convert_pct > 0.0 {
                let fill_w = ((span - 2) as f32 * self.lib.convert_pct.clamp(0.0, 1.0)) as i32;
                if fill_w > 0 {
                    c.fill_rect(x + 1, t + 545, fill_w, 6, CYAN);
                }
            }
            c.txt(x, t + 560, span, &self.lib.note, 14, false, AMBER);

            let busy = self.lib.convert_job.is_some();
            use crate::memory_budget::ResourceMode;
            let active_cfg = crate::memory_budget::shared_config();
            let active = active_cfg.mode;
            let effective_profile = crate::conversion_resources::Profile::current(active_cfg);
            let cfg_workers = self
                .studio_settings
                .get_int("compute.parallel_encodes")
                .unwrap_or(0)
                .max(0) as usize;
            let cfg_io = self
                .studio_settings
                .get_int("compute.io_chunk_bytes")
                .unwrap_or(0)
                .max(0) as usize;

            c.panel(x, t + 588, span, 106, 10, FIELD, LINE);
            let split_x = x + (span / 2).max(408);
            c.txt(
                x + 14,
                t + 598,
                split_x - x - 20,
                "Workers (Auto follows mode; YOLO uses all cores)",
                12,
                true,
                CYAN,
            );
            let wy = t + 622;
            let mut wx = x + 14;
            self.btn(
                c,
                wx,
                wy,
                32,
                32,
                if busy { "" } else { "lib:convert-workers-dec" },
                "-",
                0,
            );
            wx += 38;
            let worker_badge = if cfg_workers == 0 {
                format!("Auto ({})", effective_profile.workers)
            } else if active.is_yolo() {
                format!("{cfg_workers} (YOLO {})", effective_profile.workers)
            } else {
                format!("{cfg_workers} worker{}", if cfg_workers == 1 { "" } else { "s" })
            };
            c.txt(wx, wy + 7, 94, &worker_badge, 13, true, WHITE);
            wx += 98;
            self.btn(
                c,
                wx,
                wy,
                32,
                32,
                if busy { "" } else { "lib:convert-workers-inc" },
                "+",
                0,
            );
            wx += 40;
            for (val, bw, lbl) in [
                (0usize, 54i32, "Auto"),
                (1, 34, "1"),
                (2, 34, "2"),
                (4, 34, "4"),
            ] {
                let action = format!("cfg:set:compute.parallel_encodes:{val}");
                self.btn(
                    c,
                    wx,
                    wy,
                    bw,
                    32,
                    if busy { "" } else { &action },
                    lbl,
                    if cfg_workers == val { 2 } else { 0 },
                );
                wx += bw + 6;
            }

            c.txt(
                split_x,
                t + 598,
                right - split_x - 14,
                "I/O chunk size (Auto follows mode; YOLO uncapped)",
                12,
                true,
                CYAN,
            );
            let mut ix = split_x;
            for (bytes, bw, lbl) in [
                (0usize, 54i32, "Auto"),
                (64 << 10, 56, "64K"),
                (256 << 10, 62, "256K"),
                (1 << 20, 52, "1M"),
                (4 << 20, 52, "4M"),
                (16 << 20, 58, "16M"),
            ] {
                let action = format!("cfg:set:compute.io_chunk_bytes:{bytes}");
                self.btn(
                    c,
                    ix,
                    wy,
                    bw,
                    32,
                    if busy { "" } else { &action },
                    lbl,
                    if cfg_io == bytes { 2 } else { 0 },
                );
                ix += bw + 6;
            }
            let io_label = if effective_profile.io_bytes >= (1 << 20)
                && effective_profile.io_bytes % (1 << 20) == 0
            {
                format!("{} MiB", effective_profile.io_bytes >> 20)
            } else if effective_profile.io_bytes >= 1024
                && effective_profile.io_bytes % 1024 == 0
            {
                format!("{} KiB", effective_profile.io_bytes >> 10)
            } else {
                format!("{} B", effective_profile.io_bytes)
            };
            c.txt(
                x + 14,
                t + 664,
                span - 28,
                &format!(
                    "Effective schedule: {} · {} worker slot{} · {} I/O chunk{}",
                    active.label(),
                    effective_profile.workers,
                    if effective_profile.workers == 1 { "" } else { "s" },
                    io_label,
                    if active.is_yolo() { " · software caps lifted" } else { "" },
                ),
                12,
                false,
                SOFT,
            );

            let width = ((span - 212) / 3).min(150);
            for (i, mode) in [ResourceMode::Standard, ResourceMode::Performance, ResourceMode::Yolo]
                .into_iter().enumerate()
            {
                let action = format!("cfg:set:memory_budget.mode:{}", mode.key());
                self.btn(c, x + (width + 8) * i as i32, bottom - 58, width, 38,
                    if busy { "" } else { &action }, mode.label(), if mode == active { 2 } else { 0 });
            }
            self.btn(
                c,
                right - 180,
                bottom - 58,
                180,
                38,
                if busy { "" } else { "lib:convert-run" },
                if busy { "Converting…" } else { "Convert now" },
                1,
            );
            return;
        }
        if self.lib.stream_view {
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            if self.lib.radio.visible {
                self.radio_panel(c, x, t, span, bottom);
                return;
            }
            c.txt(
                x,
                t + 16,
                span - 300,
                "Stream Capture, Scheduler, Radio & Podcasts",
                22,
                true,
                WHITE,
            );
            self.btn(c, right - 285, t + 14, 179, 32, "lib:radio-open", "Radio & Podcasts", 2);
            self.btn(c, right - 96, t + 14, 96, 32, "lib:stream-back", "Back", 0);

            // R6 segmented workspace switcher (zero scrolling, zero dropdowns).
            for (tab_i, lbl) in [
                "Direct Capture",
                "Scheduler",
                "Radio & Wishlist",
                "Podcasts",
            ]
            .iter()
            .enumerate()
            {
                let tw = (span - 30) / 4;
                self.btn(
                    c,
                    x + tab_i as i32 * (tw + 10),
                    t + 54,
                    tw,
                    30,
                    &format!("lib:stream-tab:{tab_i}"),
                    lbl,
                    if self.lib.stream_tab == tab_i { 2 } else { 0 },
                );
            }

            if self.lib.stream_tab == 1 {
                let sched_status = self
                    .stream_scheduler
                    .as_ref()
                    .map(|w| w.status())
                    .unwrap_or_default();
                c.txt(
                    x,
                    t + 96,
                    span,
                    &format!(
                        "Background Scheduler: {}  ·  Pending: {}  ·  Completed: {}  ·  Failed: {}",
                        if sched_status.running { "Active" } else { "Stopped" },
                        sched_status.pending_count,
                        sched_status.completed_count,
                        sched_status.failed_count
                    ),
                    13,
                    true,
                    GREEN,
                );
                let url_text = self.lib.stream_url.clone();
                self.disc_field(c, x, t + 120, span, "stream-url", &url_text, "Scheduled stream or podcast feed URL");
                let title_text = self.lib.stream_title.clone();
                self.disc_field(c, x, t + 164, span, "stream-title", &title_text, "Scheduled capture name");

                c.txt(x, t + 210, 120, "Recurrence", 13, true, CYAN);
                for (i, lbl) in ["Once", "Daily", "Weekly"].iter().enumerate() {
                    self.btn(
                        c,
                        x + 124 + i as i32 * 96,
                        t + 206,
                        88,
                        30,
                        &format!("lib:stream-sched-recur:{i}"),
                        lbl,
                        if self.lib.stream_sched_recur == i { 2 } else { 0 },
                    );
                }
                c.txt(x + 430, t + 210, 80, "Duration", 13, true, CYAN);
                for (i, &(secs, lbl)) in [(60u64, "1m"), (900, "15m"), (1800, "30m"), (3600, "60m")]
                    .iter()
                    .enumerate()
                {
                    self.btn(
                        c,
                        x + 514 + i as i32 * 70,
                        t + 206,
                        64,
                        30,
                        &format!("lib:stream-sched-dur:{secs}"),
                        lbl,
                        if self.lib.stream_sched_dur_secs == secs { 2 } else { 0 },
                    );
                }

                self.btn(c, x, t + 248, 190, 34, "lib:stream-sched-add", "Schedule (+60s)", 1);
                self.btn(c, x + 202, t + 248, 160, 34, "lib:stream-sched-run-due", "Run Due Now", 0);

                let sched_path = disc_library::stream_ingest::default_schedule_path(&home());
                let sched = disc_library::stream_ingest::RecordingSchedule::load(&sched_path)
                    .unwrap_or_default();
                for (idx, entry) in sched.entries.iter().take(4).enumerate() {
                    let ry = t + 296 + idx as i32 * 44;
                    c.panel(x, ry, span, 38, 8, FIELD, LINE);
                    c.txt(
                        x + 12,
                        ry + 10,
                        span - 130,
                        &format!(
                            "{}  ·  {:?}  ·  {:?}  ·  {}s",
                            entry.name, entry.recurrence, entry.status, entry.duration_secs
                        ),
                        13,
                        false,
                        WHITE,
                    );
                    self.btn(
                        c,
                        right - 102,
                        ry + 4,
                        92,
                        30,
                        &format!("lib:stream-sched-cancel:{}", entry.id),
                        "Cancel",
                        0,
                    );
                }
                c.txt(x, bottom - 46, span, &self.lib.note, 13, false, AMBER);
                return;
            }

            if self.lib.stream_tab == 2 {
                c.txt(x, t + 94, span, "Live Radio Station Directory (filter by name, genre, or country)", 13, true, CYAN);
                let q_text = self.lib.stream_radio_query.clone();
                self.disc_field(c, x, t + 114, span, "stream-radio-q", &q_text, "Filter stations (e.g. Jazz, Ambient, Classical, Rock)…");
                let cat_path = disc_library::stream_ingest::default_catalog_path(&home());
                let cat = disc_library::stream_ingest::RadioCatalog::load_or_default(&cat_path)
                    .unwrap_or_default();
                let matches = cat.search(&self.lib.stream_radio_query, None, 0);
                for (idx, st) in matches.into_iter().take(4).enumerate() {
                    let ry = t + 158 + idx as i32 * 40;
                    c.panel(x, ry, span, 34, 8, FIELD, LINE);
                    c.txt(
                        x + 12,
                        ry + 8,
                        span - 140,
                        &format!("{}  ·  {}  ·  {} kbps {}", st.name, st.genre, st.bitrate_kbps, st.format),
                        13,
                        false,
                        WHITE,
                    );
                    self.btn(
                        c,
                        right - 116,
                        ry + 3,
                        108,
                        28,
                        &format!("lib:stream-radio-pick:{}", st.id),
                        "Use Station",
                        2,
                    );
                }
                c.txt(x, t + 330, span, "Capture Wishlist (auto-fulfilled when matching songs record)", 13, true, CYAN);
                let wa = self.lib.stream_wish_artist.clone();
                let wt = self.lib.stream_wish_title.clone();
                let half = (span - 138) / 2;
                self.disc_field(c, x, t + 350, half, "stream-wish-artist", &wa, "Artist…");
                self.disc_field(c, x + half + 10, t + 350, half, "stream-wish-title", &wt, "Track title…");
                self.btn(c, right - 116, t + 350, 116, 34, "lib:stream-wish-add", "Add Wish", 1);

                let wl_path = disc_library::stream_ingest::default_wishlist_path(&home());
                let wl = disc_library::stream_ingest::CaptureWishlist::load(&wl_path)
                    .unwrap_or_default();
                for (idx, item) in wl.items.iter().take(3).enumerate() {
                    let ry = t + 394 + idx as i32 * 38;
                    c.panel(x, ry, span, 32, 8, FIELD, LINE);
                    c.txt(
                        x + 12,
                        ry + 7,
                        span - 120,
                        &format!("{} — {}  [{:?}]", item.artist, item.title, item.status),
                        13,
                        false,
                        WHITE,
                    );
                    self.btn(
                        c,
                        right - 96,
                        ry + 3,
                        88,
                        26,
                        &format!("lib:stream-wish-rm:{}", item.id),
                        "Remove",
                        0,
                    );
                }
                c.txt(x, bottom - 46, span, &self.lib.note, 13, false, AMBER);
                return;
            }

            if self.lib.stream_tab == 3 {
                c.txt(x, t + 94, span, "Podcast RSS / Atom Subscriptions (auto-synced with episode deduplication)", 13, true, CYAN);
                let url_text = self.lib.stream_url.clone();
                self.disc_field(c, x, t + 114, span, "stream-url", &url_text, "https://example.org/podcast.rss");
                let title_text = self.lib.stream_title.clone();
                self.disc_field(c, x, t + 158, span - 290, "stream-title", &title_text, "Podcast show name");
                self.btn(c, right - 278, t + 158, 132, 34, "lib:stream-pod-sub", "Subscribe", 1);
                self.btn(c, right - 136, t + 158, 136, 34, "lib:stream-pod-sync", "Sync All Now", 0);

                let subs_path = disc_library::stream_ingest::default_subscriptions_path(&home());
                let subs = disc_library::stream_ingest::PodcastSubscriptions::load(&subs_path)
                    .unwrap_or_default();
                for (idx, sub) in subs.subscriptions.iter().take(5).enumerate() {
                    let ry = t + 210 + idx as i32 * 44;
                    c.panel(x, ry, span, 38, 8, FIELD, LINE);
                    c.txt(
                        x + 12,
                        ry + 10,
                        span - 140,
                        &format!(
                            "{}  ·  {} episode(s) saved  ·  {}",
                            sub.title,
                            sub.seen_enclosures.len(),
                            sub.feed_url
                        ),
                        13,
                        false,
                        WHITE,
                    );
                    self.btn(
                        c,
                        right - 116,
                        ry + 4,
                        108,
                        30,
                        &format!("lib:stream-pod-rm:{}", sub.id),
                        "Unsubscribe",
                        0,
                    );
                }
                c.txt(x, bottom - 46, span, &self.lib.note, 13, false, AMBER);
                return;
            }

            let proto_badge = match disc_library::stream_ingest::StreamProtocol::detect(&self.lib.stream_url) {
                Ok(p) => format!("Detected: {}", p.label()),
                Err(_) => "Paste http(s)://…m3u8, .mpd, rtsp://, udp://, icy://, or .rss URL".into(),
            };
            c.txt(x, t + 94, 240, "Stream URL", 13, true, CYAN);
            c.txt(x + 250, t + 94, span - 250, &proto_badge, 13, false, GREEN);
            let url_text = self.lib.stream_url.clone();
            self.disc_field(
                c,
                x,
                t + 114,
                span,
                "stream-url",
                &url_text,
                "Stream URL or playlist address",
            );

            c.txt(
                x,
                t + 158,
                span,
                "Title (auto-files TV S01E01 into TV/<Show>/Season 01/ or Movies/<Title>/)",
                13,
                true,
                CYAN,
            );
            let title_text = self.lib.stream_title.clone();
            self.disc_field(
                c,
                x,
                t + 178,
                span,
                "stream-title",
                &title_text,
                "Show Name S01E01  or  Movie Title (2024)",
            );

            c.txt(x, t + 222, span, "Destination library folder", 13, true, CYAN);
            let out_text = self.lib.stream_out.clone();
            self.disc_field(
                c,
                x,
                t + 242,
                span - 140,
                "stream-out",
                &out_text,
                "Movies / TV library root folder…",
            );
            self.btn(
                c,
                right - 130,
                t + 242,
                130,
                34,
                "lib:stream-pick-out",
                "Pick folder…",
                0,
            );

            c.panel(x, t + 290, span, 140, 10, FIELD, LINE);
            c.txt(x + 16, t + 302, span - 32, "Maximum variant quality", 13, true, CYAN);
            for (i, &(h_val, lbl)) in [
                (0u32, "Best Available"),
                (2160, "4K (2160p)"),
                (1080, "1080p"),
                (720, "720p"),
            ]
            .iter()
            .enumerate()
            {
                self.btn(
                    c,
                    x + 16 + i as i32 * 168,
                    t + 324,
                    158,
                    32,
                    &format!("lib:stream-res:{h_val}"),
                    lbl,
                    if self.lib.stream_max_height == h_val { 2 } else { 0 },
                );
            }
            self.btn(
                c,
                x + 16,
                t + 372,
                286,
                34,
                "lib:stream-split",
                if self.lib.stream_episode_split {
                    "Auto-split episodes on discontinuity · On"
                } else {
                    "Auto-split episodes on discontinuity · Off"
                },
                if self.lib.stream_episode_split { 2 } else { 0 },
            );
            c.txt(
                x + 318,
                t + 380,
                span - 334,
                "DRM Black-Frame & Encryption Guard: Active (refuses Widevine/FairPlay/PlayReady)",
                13,
                true,
                GREEN,
            );

            // Live organized destination preview + captured outputs list
            let preview_root = if self.lib.stream_out.trim().is_empty() {
                PathBuf::from(&self.cfg.dest)
            } else {
                PathBuf::from(self.lib.stream_out.trim())
            };
            let preview_path = disc_library::stream_ingest::plan_organized_output(
                &preview_root,
                if self.lib.stream_title.trim().is_empty() {
                    "Stream Capture"
                } else {
                    self.lib.stream_title.trim()
                },
                0,
                "ts",
            );
            c.txt(
                x,
                t + 444,
                span,
                &format!("Target path preview: {}", preview_path.display()),
                13,
                false,
                SOFT,
            );
            if !self.lib.stream_outputs.is_empty() {
                let first_two: Vec<String> = self
                    .lib
                    .stream_outputs
                    .iter()
                    .take(2)
                    .map(|p| p.display().to_string())
                    .collect();
                c.txt(
                    x,
                    t + 470,
                    span,
                    &format!("Saved ({}): {}", self.lib.stream_outputs.len(), first_two.join("  |  ")),
                    13,
                    false,
                    CYAN,
                );
            }
            c.txt(x, t + 502, span, &self.lib.note, 14, false, AMBER);

            let busy = self.lib.stream_job.is_some();
            if busy {
                self.btn(
                    c,
                    right - 350,
                    bottom - 52,
                    156,
                    36,
                    "lib:stream-stop",
                    "Stop capture",
                    0,
                );
            }
            self.btn(
                c,
                right - 180,
                bottom - 52,
                180,
                36,
                if busy { "" } else { "lib:stream-run" },
                if busy { "Capturing…" } else { "Start capture" },
                1,
            );
            return;
        }
        if self.lib.resync_view {
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 120,
                "Lossless Audio Resync",
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 96, t + 17, 96, 34, "lib:resync-back", "Back", 0);
            c.txt(
                x,
                t + 58,
                span,
                "Shift audio to 1 ms precision, fix 24/23.976/25 fps drift, or GCC-PHAT auto-sync — zero video re-encoding.",
                14,
                false,
                SOFT,
            );

            c.txt(x, t + 90, span, "Target MP4 movie to resync", 13, true, CYAN);
            let src_text = self.lib.resync_src.clone();
            self.disc_field(
                c,
                x,
                t + 112,
                span - 140,
                "resync-src",
                &src_text,
                "Pick any saved .mp4 movie with out-of-sync audio…",
            );
            self.btn(
                c,
                right - 130,
                t + 112,
                130,
                34,
                "lib:resync-pick-src",
                "Pick MP4…",
                0,
            );

            c.txt(
                x,
                t + 160,
                span,
                "Optional reference soundtrack for 1-click GCC-PHAT Auto-Sync (.mp4, .mpg, .vob, .ac3, .wav)",
                13,
                true,
                CYAN,
            );
            let ref_text = self.lib.resync_ref.clone();
            self.disc_field(
                c,
                x,
                t + 182,
                span - 270,
                "resync-ref",
                &ref_text,
                "Optional: pick DVD feature.mpg, .ac3, or clean copy to auto-detect exact ms offset…",
            );
            self.btn(
                c,
                right - 260,
                t + 182,
                122,
                34,
                "lib:resync-pick-ref",
                "Pick ref…",
                0,
            );
            let busy = self.lib.resync_job.is_some();
            self.btn(
                c,
                right - 130,
                t + 182,
                130,
                34,
                if busy { "" } else { "lib:resync-auto" },
                "Auto-Sync",
                2,
            );

            c.panel(x, t + 234, span, 194, 10, FIELD, LINE);
            c.txt(
                x + 16,
                t + 248,
                span - 32,
                &format!(
                    "Manual audio offset: {:+} ms   (+ms delays early audio · −ms advances late audio)",
                    self.lib.resync_offset_ms
                ),
                13,
                true,
                CYAN,
            );
            let nudges: &[(i64, &str)] = &[
                (-500, "-500 ms"),
                (-100, "-100 ms"),
                (-25, "-25 ms"),
                (0, "Reset 0"),
                (25, "+25 ms"),
                (100, "+100 ms"),
                (500, "+500 ms"),
            ];
            for (i, &(delta, lbl)) in nudges.iter().enumerate() {
                let key = if delta == 0 {
                    "lib:resync-reset".to_string()
                } else {
                    format!("lib:resync-nudge:{delta}")
                };
                self.btn(
                    c,
                    x + 16 + i as i32 * 86,
                    t + 274,
                    78,
                    34,
                    &key,
                    lbl,
                    if delta == 0 && self.lib.resync_offset_ms == 0 { 2 } else { 0 },
                );
            }

            c.txt(
                x + 16,
                t + 324,
                span - 32,
                "Lossless video clock drift correction (retimes video stts without re-encoding)",
                13,
                true,
                CYAN,
            );
            for (i, lbl) in ["1.000× None", "24 → 23.976", "23.976 → 24", "25 → 23.976"]
                .iter()
                .enumerate()
            {
                self.btn(
                    c,
                    x + 16 + i as i32 * 156,
                    t + 350,
                    148,
                    34,
                    &format!("lib:resync-speed:{i}"),
                    lbl,
                    if self.lib.resync_speed_preset == i { 2 } else { 0 },
                );
            }

            c.panel(x, t + 444, span, 72, 10, FIELD, LINE);
            c.txt(
                x + 16,
                t + 462,
                span - 32,
                if self.lib.note.is_empty() {
                    "Ready. Pick an MP4 and click Inspect sync, Auto-Sync, or Apply Resync."
                } else {
                    &self.lib.note
                },
                14,
                false,
                WHITE,
            );

            self.btn(
                c,
                x,
                bottom - 58,
                140,
                38,
                if busy { "" } else { "lib:resync-check" },
                "Inspect sync",
                0,
            );
            self.btn(
                c,
                right - 364,
                bottom - 58,
                168,
                38,
                if busy { "" } else { "lib:resync-inplace" },
                if self.lib.resync_in_place {
                    "Overwrite original"
                } else {
                    "Save -synced copy"
                },
                if self.lib.resync_in_place { 2 } else { 0 },
            );
            self.btn(
                c,
                right - 186,
                bottom - 58,
                186,
                38,
                if busy { "" } else { "lib:resync-run" },
                if busy { "Resyncing…" } else { "Apply Resync" },
                1,
            );
            return;
        }
        if self.lib.formats_view {
            let fmt_decl = crate::catalog_widgets::library_formats_widget();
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
            if self.lib.search_filters_open {
                c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
                c.txt(
                    x,
                    t + 19,
                    span - 120,
                    "Library search filters & sort",
                    24,
                    true,
                    WHITE,
                );
                self.btn(
                    c,
                    right - 96,
                    t + 17,
                    96,
                    34,
                    "lib:library-filters-close",
                    "Close",
                    0,
                );
                c.txt(x, t + 64, 96, "Format", 13, true, CYAN);
                let fmt_opts = [
                    ("", "All", "lib:library-filter-format-all", 64),
                    ("movie", "Movie", "lib:library-filter-format-movie", 82),
                    ("episode", "Episode", "lib:library-filter-format-episode", 90),
                    ("audio", "Audio", "lib:library-filter-format-audio", 78),
                    ("photo", "Photo", "lib:library-filter-format-photo", 78),
                ];
                let mut fx = x + 100;
                for (val, label, action, width) in fmt_opts {
                    let active = self.lib.search_format.eq_ignore_ascii_case(val);
                    self.btn(c, fx, t + 58, width, 30, action, label, if active { 2 } else { 0 });
                    fx += width + 8;
                }
                c.txt(x, t + 100, 96, "Duplicates", 13, true, CYAN);
                let dup_opts = [
                    (None, "Any", "lib:library-filter-dup-any", 72),
                    (Some(true), "Duplicates only", "lib:library-filter-dup-yes", 142),
                    (Some(false), "Unique only", "lib:library-filter-dup-no", 118),
                ];
                let mut dx = x + 100;
                for (val, label, action, width) in dup_opts {
                    let active = self.lib.search_has_duplicate == val;
                    self.btn(c, dx, t + 94, width, 30, action, label, if active { 2 } else { 0 });
                    dx += width + 8;
                }
                let default_nfo_label = if crate::library_search::include_nfo_setting() {
                    "Setting (On)"
                } else {
                    "Setting (Off)"
                };
                let nfo_opts = [
                    (None, default_nfo_label, "lib:library-filter-nfo-default", 110),
                    (Some(true), "Include", "lib:library-filter-nfo-on", 78),
                    (Some(false), "Skip NFO", "lib:library-filter-nfo-off", 86),
                ];
                let nfo_widths = nfo_opts.map(|(_, _, _, width)| width);
                let nfo_buttons_w: i32 = nfo_widths.iter().copied().sum::<i32>()
                    + 8 * i32::try_from(nfo_widths.len().saturating_sub(1)).unwrap_or(0);
                let (wide_nfo_label_x, wide_nfo_label_w, wide_nfo_buttons_x) =
                    Self::library_filter_nfo_layout(c, dx, right, &nfo_widths);
                let wide_nfo_end_x = (wide_nfo_buttons_x - x) + nfo_buttons_w;
                let wide_note_w = disc_library::ui_font::measure_width(
                    crate::library_search::INCLUDE_NFO_POPUP_NOTE_WIDE,
                    13,
                    false,
                );
                // Wide layout places the final field row at y = t + 541 (disc_field height 34,
                // wide row pitch 41 => 7 px vertical gap) above the footer buttons at y = bottom - 58.
                let wide_fits_h = t + 541 + 34 + 7 <= bottom - 58;
                let compact = span < wide_nfo_end_x || span < wide_note_w || !wide_fits_h;
                if compact {
                    let (_, measured_compact_w, _) =
                        Self::library_filter_nfo_layout(c, x - 18, right, &nfo_widths);
                    let compact_max_w = (right - x - nfo_buttons_w - 4).max(96);
                    let compact_label_w = measured_compact_w.clamp(96, compact_max_w);
                    c.txt(x, t + 136, compact_label_w, "NFO files", 13, true, CYAN);
                    let mut nx = x + compact_label_w + 4;
                    for (val, label, action, width) in nfo_opts {
                        let active = self.lib.search_include_nfo == val;
                        self.btn(c, nx, t + 130, width, 30, action, label, if active { 2 } else { 0 });
                        nx += width + 8;
                    }
                    let nfo_note = if wide_note_w <= span {
                        crate::library_search::INCLUDE_NFO_POPUP_NOTE_WIDE
                    } else {
                        crate::library_search::INCLUDE_NFO_POPUP_NOTE_COMPACT
                    };
                    c.txt(x, t + 165, span, nfo_note, 13, false, SOFT);
                } else {
                    c.txt(
                        wide_nfo_label_x,
                        t + 100,
                        wide_nfo_label_w,
                        "NFO files",
                        13,
                        true,
                        CYAN,
                    );
                    let mut nx = wide_nfo_buttons_x;
                    for (val, label, action, width) in nfo_opts {
                        let active = self.lib.search_include_nfo == val;
                        self.btn(c, nx, t + 94, width, 30, action, label, if active { 2 } else { 0 });
                        nx += width + 8;
                    }
                    c.txt(
                        x,
                        t + 128,
                        span,
                        crate::library_search::INCLUDE_NFO_POPUP_NOTE_WIDE,
                        13,
                        false,
                        SOFT,
                    );
                }
                let active_sort = self.library_search_sort_field();
                let col_w = (span - 24) / 2;
                let col2 = x + col_w + 24;
                let half_w = (col_w - 10) / 2;
                let genre = self.lib.search_genre.clone();
                let collection = self.lib.search_collection.clone();
                let person = self.lib.search_person.clone();
                let actor = self.lib.search_actor.clone();
                let director = self.lib.search_director.clone();
                let artist = self.lib.search_artist.clone();
                let album = self.lib.search_album.clone();
                let min_bitrate = self.lib.search_min_bitrate.clone();
                let max_bitrate = self.lib.search_max_bitrate.clone();
                let audio_lang = self.lib.search_audio_language.clone();
                let sub_lang = self.lib.search_subtitle_language.clone();
                let codec = self.lib.search_codec.clone();
                let resolution = self.lib.search_resolution.clone();
                let year_min = self.lib.search_year_min.clone();
                let year_max = self.lib.search_year_max.clone();
                let min_dur = self.lib.search_min_duration.clone();
                let max_dur = self.lib.search_max_duration.clone();
                let limit = self.lib.search_limit.clone();
                let offset = self.lib.search_offset.clone();
                let workers = self.lib.search_workers.clone();
                let effective_w = crate::library_search::resolve_workers(
                    self.lib.search_workers.trim().parse::<usize>().ok().filter(|n| *n > 0),
                );
                if compact {
                    c.txt(x, t + 190, 72, "Sort by", 13, true, CYAN);
                    let sort_btn_w = (right - 108 - 8) - (x + 76);
                    self.btn(
                        c,
                        x + 76,
                        t + 185,
                        sort_btn_w,
                        26,
                        "lib:library-sort-field",
                        &format!("Sort: {active_sort}"),
                        2,
                    );
                    self.btn(
                        c,
                        right - 108,
                        t + 185,
                        108,
                        26,
                        "lib:library-sort-dir",
                        if self.lib.search_sort_desc {
                            "Order: Desc"
                        } else {
                            "Order: Asc"
                        },
                        if self.lib.search_sort_desc { 2 } else { 0 },
                    );
                    let active_page = match self.lib.search_filters_page {
                        0 => 0,
                        1 => 1,
                        _ => 2,
                    };
                    c.txt(x, t + 221, 72, "Fields", 13, true, CYAN);
                    let seg_w = (span - 76 - 16) / 3;
                    for (idx, (label, action)) in [
                        ("Credits & Tags", "lib:library-filters-page-credits"),
                        ("Media & Music", "lib:library-filters-page-media"),
                        ("Ranges & Limits", "lib:library-filters-page-ranges"),
                    ]
                    .iter()
                    .enumerate()
                    {
                        let bx = x + 76 + (seg_w + 8) * idx as i32;
                        self.btn(
                            c,
                            bx,
                            t + 216,
                            seg_w,
                            26,
                            action,
                            label,
                            if active_page == idx { 2 } else { 0 },
                        );
                    }
                    let row1 = t + 248;
                    let row2 = t + 288;
                    let row3 = t + 328;
                    match active_page {
                        0 => {
                            self.disc_field(c, x, row1, col_w, "library-search-actor", &actor, "Actor");
                            self.disc_field(c, col2, row1, col_w, "library-search-director", &director, "Director");
                            self.disc_field(c, x, row2, col_w, "library-search-person", &person, "Person");
                            self.disc_field(c, col2, row2, col_w, "library-search-genre", &genre, "Genre");
                            self.disc_field(c, x, row3, col_w, "library-search-collection", &collection, "Collection");
                            self.disc_field(c, col2, row3, col_w, "library-search-workers", &workers, "Workers (0=auto)");
                        }
                        1 => {
                            self.disc_field(c, x, row1, col_w, "library-search-audio-lang", &audio_lang, "Audio language");
                            self.disc_field(c, col2, row1, col_w, "library-search-sub-lang", &sub_lang, "Subtitle language");
                            self.disc_field(c, x, row2, col_w, "library-search-codec", &codec, "Codec (hevc, avc1, opus)");
                            self.disc_field(c, col2, row2, col_w, "library-search-resolution", &resolution, "Resolution (2160p, 1080p)");
                            self.disc_field(c, x, row3, col_w, "library-search-artist", &artist, "Artist");
                            self.disc_field(c, col2, row3, col_w, "library-search-album", &album, "Album");
                        }
                        _ => {
                            self.disc_field(c, x, row1, half_w, "library-search-year-min", &year_min, "Year min");
                            self.disc_field(c, x + half_w + 10, row1, half_w, "library-search-year-max", &year_max, "Year max");
                            self.disc_field(c, col2, row1, half_w, "library-search-min-dur", &min_dur, "Min dur (s)");
                            self.disc_field(c, col2 + half_w + 10, row1, half_w, "library-search-max-dur", &max_dur, "Max dur (s)");
                            self.disc_field(c, x, row2, half_w, "library-search-min-bitrate", &min_bitrate, "Min bitrate");
                            self.disc_field(c, x + half_w + 10, row2, half_w, "library-search-max-bitrate", &max_bitrate, "Max bitrate");
                            self.disc_field(c, col2, row2, half_w, "library-search-limit", &limit, "Limit");
                            self.disc_field(c, col2 + half_w + 10, row2, half_w, "library-search-offset", &offset, "Offset");
                        }
                    }
                    c.txt(
                        x,
                        t + 366,
                        span,
                        &format!(
                            "{} active filter(s)  ·  effective probe workers: {effective_w}",
                            self.library_search_filter_count()
                        ),
                        12,
                        false,
                        SOFT,
                    );
                } else {
                    c.txt(x, t + 154, 96, "Sort by", 13, true, CYAN);
                    let mut sx = x + 100;
                    for (idx, field) in crate::library_search::SORT_FIELDS.iter().enumerate() {
                        let row_y = t + 148 + 34 * i32::try_from(idx / 5).unwrap_or(0);
                        if idx % 5 == 0 {
                            sx = x + 100;
                        }
                        let btn_w = 104;
                        let active = active_sort == *field;
                        self.btn(
                            c,
                            sx,
                            row_y,
                            btn_w,
                            28,
                            &format!("lib:library-sort-field-{field}"),
                            field,
                            if active { 2 } else { 0 },
                        );
                        sx += btn_w + 8;
                    }
                    self.btn(
                        c,
                        right - 132,
                        t + 148,
                        132,
                        28,
                        "lib:library-sort-dir",
                        if self.lib.search_sort_desc {
                            "Order: Desc"
                        } else {
                            "Order: Asc"
                        },
                        if self.lib.search_sort_desc { 2 } else { 0 },
                    );
                    self.disc_field(c, x, t + 254, col_w, "library-search-genre", &genre, "Genre (e.g. Drama, Science Fiction)");
                    self.disc_field(c, x, t + 295, col_w, "library-search-collection", &collection, "Collection / series / album");
                    self.disc_field(c, x, t + 336, col_w, "library-search-person", &person, "Person (director, actor, artist, writer)");
                    self.disc_field(c, x, t + 377, col_w, "library-search-audio-lang", &audio_lang, "Audio language (e.g. English, eng, spa)");
                    self.disc_field(c, x, t + 418, col_w, "library-search-sub-lang", &sub_lang, "Subtitle language (e.g. Spanish, spa)");
                    self.disc_field(c, x, t + 459, col_w, "library-search-codec", &codec, "Codec (e.g. hevc, avc1, mp4a, opus)");
                    self.disc_field(c, x, t + 500, col_w, "library-search-artist", &artist, "Artist (e.g. Miles Davis)");
                    self.disc_field(c, x, t + 541, col_w, "library-search-album", &album, "Album (e.g. Kind of Blue)");
                    self.disc_field(c, col2, t + 254, col_w, "library-search-resolution", &resolution, "Resolution (e.g. 2160p, 1080p, 320x240)");
                    self.disc_field(c, col2, t + 295, half_w, "library-search-year-min", &year_min, "Year min");
                    self.disc_field(c, col2 + half_w + 10, t + 295, half_w, "library-search-year-max", &year_max, "Year max");
                    self.disc_field(c, col2, t + 336, half_w, "library-search-min-dur", &min_dur, "Min duration (s)");
                    self.disc_field(c, col2 + half_w + 10, t + 336, half_w, "library-search-max-dur", &max_dur, "Max duration (s)");
                    self.disc_field(c, col2, t + 377, half_w, "library-search-min-bitrate", &min_bitrate, "Min bitrate (bps)");
                    self.disc_field(c, col2 + half_w + 10, t + 377, half_w, "library-search-max-bitrate", &max_bitrate, "Max bitrate (bps)");
                    self.disc_field(c, col2, t + 418, half_w, "library-search-limit", &limit, "Limit");
                    self.disc_field(c, col2 + half_w + 10, t + 418, half_w, "library-search-offset", &offset, "Offset");
                    self.disc_field(c, col2, t + 459, col_w, "library-search-workers", &workers, "Probe workers (0 = auto, positive = explicit)");
                    self.disc_field(c, col2, t + 500, half_w, "library-search-actor", &actor, "Actor");
                    self.disc_field(c, col2 + half_w + 10, t + 500, half_w, "library-search-director", &director, "Director");
                    c.txt(
                        col2,
                        t + 545,
                        col_w,
                        &format!(
                            "{} active filter(s)   ·   effective probe workers: {effective_w}",
                            self.library_search_filter_count()
                        ),
                        13,
                        false,
                        SOFT,
                    );
                }
                self.btn(c, x, bottom - 58, 136, 36, "lib:library-filters-apply", "Apply search", 1);
                self.btn(c, x + 146, bottom - 58, 126, 36, "lib:library-filters-reset", "Reset filters", 0);
                self.btn(c, x + 282, bottom - 58, 100, 36, "lib:library-reindex", "Reindex", 0);
                self.btn(c, x + 392, bottom - 58, 92, 36, "lib:library-filters-close", "Close", 0);
                let footer_note_offset = 392 + 92 + 12;
                let inline_note_w = span - footer_note_offset;
                if inline_note_w > 0
                    && disc_library::ui_font::measure_width(&self.lib.note, 14, false)
                        <= inline_note_w
                {
                    c.txt(
                        x + footer_note_offset,
                        bottom - 50,
                        inline_note_w,
                        &self.lib.note,
                        14,
                        false,
                        AMBER,
                    );
                } else {
                    c.txt(x, bottom - 20, span, &self.lib.note, 12, false, AMBER);
                }
                return;
            }
            if self.lib.search_saved_open {
                c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
                c.txt(
                    x,
                    t + 19,
                    span - 120,
                    "Saved library searches",
                    24,
                    true,
                    WHITE,
                );
                self.btn(
                    c,
                    right - 96,
                    t + 17,
                    96,
                    34,
                    "lib:library-saved-close",
                    "Close",
                    0,
                );
                let saved_name = self.lib.search_saved_name.clone();
                self.disc_field(
                    c,
                    x,
                    t + 64,
                    span - 166,
                    "library-saved-name",
                    &saved_name,
                    "Name to save current query and filters",
                );
                self.btn(
                    c,
                    right - 156,
                    t + 64,
                    156,
                    34,
                    "lib:library-saved-save",
                    "Save current",
                    1,
                );
                c.txt(
                    x,
                    t + 108,
                    span,
                    &format!(
                        "{} SAVED SEARCH(ES)   /   CURRENT QUERY: {:?}   /   {} FILTER(S)",
                        self.lib.search_saved_list.len(),
                        self.lib.search_query.trim(),
                        self.library_search_filter_count(),
                    ),
                    13,
                    true,
                    CYAN,
                );
                let saved_rows = ((sh - 210) / 42).max(1) as usize;
                let start = self
                    .lib
                    .search_saved_pos
                    .min(self.lib.search_saved_list.len().saturating_sub(1));
                self.lib.search_saved_pos = start;
                if self.lib.search_saved_list.is_empty() {
                    c.txt(
                        x,
                        t + 146,
                        span,
                        "No saved searches yet. Name the current search above and press Save current.",
                        16,
                        true,
                        WHITE,
                    );
                } else {
                    let saved_snapshot = self.lib.search_saved_list.clone();
                    for (offset_idx, item) in saved_snapshot
                        .iter()
                        .enumerate()
                        .skip(start)
                        .take(saved_rows)
                    {
                        let ry = t + 138 + (offset_idx - start) as i32 * 42;
                        let name = item["name"].as_str().unwrap_or("(unnamed)");
                        let summary = item["query"].to_string();
                        c.txt(x, ry + 8, 220, name, 15, true, WHITE);
                        c.txt(x + 230, ry + 10, span - 420, &summary, 13, false, SOFT);
                        self.btn(
                            c,
                            right - 176,
                            ry + 4,
                            80,
                            32,
                            &format!("lib:library-saved-run:{offset_idx}"),
                            "Run",
                            1,
                        );
                        self.btn(
                            c,
                            right - 88,
                            ry + 4,
                            88,
                            32,
                            &format!("lib:library-saved-del:{offset_idx}"),
                            "Delete",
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
                    if start > 0 { "lib:prev" } else { "" },
                    "Previous",
                    0,
                );
                self.btn(
                    c,
                    x + 110,
                    bottom - 58,
                    86,
                    36,
                    if start + saved_rows < self.lib.search_saved_list.len() {
                        "lib:next"
                    } else {
                        ""
                    },
                    "Next",
                    0,
                );
                c.txt(x + 210, bottom - 50, span - 210, &self.lib.note, 14, false, AMBER);
                return;
            }
            let lib_decl = crate::catalog_widgets::library_catalog();
            let catalog_dir = crate::engine_cli::library_catalog_config().catalog_dir;
            let catalog = crate::library_catalog::Catalog::open(&catalog_dir)
                .unwrap_or_else(|_| crate::library_catalog::Catalog::empty(&catalog_dir));
            let library_view = crate::catalog_widgets::library_view(&catalog);
            let journal_scan = catalog.scan_journal();
            let library_error = match (&library_view, &journal_scan) {
                (Ok(_), Ok(_)) => String::new(),
                (Err(error), _) | (_, Err(error)) => error.clone(),
            };
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 736,
                lib_decl.root_title("Library"),
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 724, t + 17, 90, 34, "lib:credits-search", "Credits", 0);
            self.btn(c, right - 626, t + 17, 106, 34, "lib:subtitles", "Subtitles", 0);
            self.btn(c, right - 512, t + 17, 146, 34, "lib:versions", "Media versions", 0);
            self.btn(c, right - 358, t + 17, 98, 34, "lib:playlists", "Playlists", 1);
            self.btn(c, right - 252, t + 17, 168, 34, "lib:watch", "Continue Watching", 2);
            self.btn(c, right - 76, t + 17, 76, 34, "lib:library-back", "Back", 0);
            let actions = crate::catalog_widgets::library_actions();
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
            let search_query = self.lib.search_query.clone();
            let filter_count = self.library_search_filter_count();
            let filters_label = if filter_count > 0 {
                format!("Filters ({filter_count})")
            } else {
                "Filters".to_owned()
            };
            let saved_label = if self.lib.search_saved_list.is_empty() {
                "Saved".to_owned()
            } else {
                format!("Saved ({})", self.lib.search_saved_list.len())
            };
            self.disc_field(
                c,
                x,
                t + 106,
                span - 364,
                "library-search",
                &search_query,
                "Search title, people, artist, album, year, genre, collection, languages, resolution, codec, bitrate, duration or path",
            );
            self.btn(
                c,
                right - 354,
                t + 106,
                106,
                34,
                "lib:library-filters",
                &filters_label,
                if filter_count > 0 { 2 } else { 0 },
            );
            self.btn(
                c,
                right - 240,
                t + 106,
                102,
                34,
                "lib:library-saved",
                &saved_label,
                if self.lib.search_active_saved.is_some() { 2 } else { 0 },
            );
            self.btn(
                c,
                right - 130,
                t + 106,
                130,
                34,
                "lib:library-search",
                if self.lib.search_view { "Clear" } else { "Search" },
                if self.lib.search_view { 0 } else { 1 },
            );
            // Inline segmented quick-filter and sort controls (no dropdowns per R6).
            let mut qx = x;
            for (val, label, action, width) in [
                ("", "All", "lib:library-filter-format-all", 48),
                ("movie", "Movie", "lib:library-filter-format-movie", 66),
                ("episode", "Episode", "lib:library-filter-format-episode", 76),
                ("audio", "Audio", "lib:library-filter-format-audio", 62),
                ("photo", "Photo", "lib:library-filter-format-photo", 62),
            ] {
                let active = self.lib.search_format.eq_ignore_ascii_case(val);
                self.btn(c, qx, t + 146, width, 28, action, label, if active { 2 } else { 0 });
                qx += width + 4;
            }
            qx += 6;
            let dup_label = match self.lib.search_has_duplicate {
                None => "Dupes: Any",
                Some(true) => "Dupes: Yes",
                Some(false) => "Dupes: No",
            };
            self.btn(
                c,
                qx,
                t + 146,
                112,
                28,
                "lib:library-filter-dup",
                dup_label,
                if self.lib.search_has_duplicate.is_some() { 2 } else { 0 },
            );
            qx += 120;
            let sort_label = format!("Sort: {}", self.library_search_sort_field());
            self.btn(c, qx, t + 146, 138, 28, "lib:library-sort-field", &sort_label, 0);
            qx += 142;
            self.btn(
                c,
                qx,
                t + 146,
                56,
                28,
                "lib:library-sort-dir",
                if self.lib.search_sort_desc { "Desc" } else { "Asc" },
                if self.lib.search_sort_desc { 2 } else { 0 },
            );
            qx += 64;
            self.btn(c, qx, t + 146, 82, 28, "lib:library-reindex", "Reindex", 0);
            if self.lib.search_view || filter_count > 0 {
                self.btn(
                    c,
                    qx + 88,
                    t + 146,
                    72,
                    28,
                    "lib:library-search-clear",
                    "Reset",
                    0,
                );
            }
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
            let stats_line = if self.lib.search_view {
                let matched = self.lib.search_json["matched"].as_u64().unwrap_or(0);
                let indexed = self.lib.search_json["total_indexed"].as_u64().unwrap_or(0);
                let workers = self.lib.search_json["workers"].as_u64().unwrap_or(1);
                format!(
                    "SEARCH   /   {matched} MATCH(ES) OF {indexed} INDEXED   /   {workers} WORKER(S)   /   {entry_count} CATALOGUED   /   {missing_count} MISSING"
                )
            } else {
                format!(
                    "{entry_count} CATALOGUED   /   {missing_count} MISSING   /   {exact} IDENTICAL CONTENT   /   {probable} MATCHING STRUCTURE   /   {journal_count} JOURNAL JOB(S)"
                )
            };
            c.txt(
                x,
                t + 184,
                span,
                &stats_line,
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
                        let marked = if row.marked > 0 {
                            format!(", {} marked", row.marked)
                        } else {
                            String::new()
                        };
                        format!(
                            "{} file(s) over {} season(s){repeated}{marked}",
                            row.files, row.seasons
                        )
                    } else {
                        let marked = if row.marked > 0 {
                            format!(", {} marked", row.marked)
                        } else {
                            String::new()
                        };
                        format!("{} file(s){marked}", row.files)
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
            if self.lib.search_view {
                rows_text.clear();
                if let Some(results) = self.lib.search_json["results"].as_array() {
                    for row in results {
                        let title = row["title"].as_str().unwrap_or("").to_owned();
                        let path = row["path"].as_str().unwrap_or("").to_owned();
                        let mut meta: Vec<String> = Vec::new();
                        if let Some(format) = row["format"].as_str() {
                            meta.push(format.to_owned());
                        }
                        if let Some(year) = row["year"].as_i64().filter(|year| *year > 0) {
                            meta.push(year.to_string());
                        }
                        if let Some(artist) =
                            row["artist"].as_str().filter(|text| !text.is_empty())
                        {
                            meta.push(artist.to_owned());
                        }
                        if let Some(album) = row["album"].as_str().filter(|text| !text.is_empty())
                        {
                            meta.push(album.to_owned());
                        }
                        if let Some(genre) = row["genre"].as_str().filter(|text| !text.is_empty()) {
                            meta.push(genre.to_owned());
                        }
                        if let Some(collection) =
                            row["collection"].as_str().filter(|text| !text.is_empty())
                        {
                            meta.push(collection.to_owned());
                        }
                        if let Some(resolution) =
                            row["resolution"].as_str().filter(|text| !text.is_empty())
                        {
                            meta.push(resolution.to_owned());
                        }
                        if let Some(duration) =
                            row["duration_seconds"].as_u64().filter(|secs| *secs > 0)
                        {
                            meta.push(format!("{duration}s"));
                        }
                        if let Some(langs) = row["audio_languages"].as_array() {
                            let codes: Vec<&str> =
                                langs.iter().filter_map(|v| v.as_str()).collect();
                            if !codes.is_empty() {
                                meta.push(format!("audio:{}", codes.join(",")));
                            }
                        }
                        if let Some(langs) = row["subtitle_languages"].as_array() {
                            let codes: Vec<&str> =
                                langs.iter().filter_map(|v| v.as_str()).collect();
                            if !codes.is_empty() {
                                meta.push(format!("sub:{}", codes.join(",")));
                            }
                        }
                        if let Some(codecs) = row["codecs"].as_array() {
                            for codec in codecs.iter().filter_map(|value| value.as_str()) {
                                meta.push(codec.to_owned());
                            }
                        }
                        let detail = if meta.is_empty() {
                            path
                        } else {
                            format!("{path}   ·   {}", meta.join(" / "))
                        };
                        rows_text.push((
                            title,
                            detail,
                            row["duplicate"].as_bool().unwrap_or(false),
                        ));
                    }
                }
            }
            let visual_rows = wrap_catalog_rows(&rows_text, span);
            let rows = ((sh - 274) / 28).max(1) as usize;
            self.lib.rows = rows;
            let pos = self.lib.pos.min(visual_rows.len().saturating_sub(1));
            self.lib.pos = pos;
            if visual_rows.is_empty() {
                c.txt(
                    x,
                    t + 220,
                    span,
                    if self.lib.search_view {
                        "No files match this search. Clear it to show the catalog."
                    } else {
                        "Nothing catalogued yet. Refresh the catalog to read the movie folder."
                    },
                    17,
                    true,
                    WHITE,
                );
            }
            for (idx, (left_t, right_t, flagged)) in
                visual_rows.iter().enumerate().skip(pos).take(rows)
            {
                let y = t + 212 + (idx - pos) as i32 * 28;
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
            let cat_decl = crate::catalog_widgets::organizer_catalog_widget();
            c.panel(l, t, sw, sh, 21, PANEL, 0x3c536a);
            c.txt(
                x,
                t + 19,
                span - 286,
                cat_decl.root_title("Media catalog & duplicates"),
                24,
                true,
                WHITE,
            );
            self.btn(c, right - 270, t + 17, 164, 34, "lib:versions", "Media versions", 0);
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
                span - 310,
                &format!("TV shows     {}", s.tv.display()),
                15,
                true,
                WHITE,
            );
            self.btn(c, right - 294, t + 78, 134, 34, "lib:resync", "Audio Resync", 2);
            self.btn(c, right - 152, t + 78, 152, 34, "lib:tv", "TV folder…", 0);
            self.btn(
                c,
                x,
                t + 121,
                178,
                36,
                "lib:group",
                if s.group {
                    "Group sequels · On"
                } else {
                    "Group sequels · Off"
                },
                if s.group { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 186,
                t + 121,
                186,
                36,
                "lib:review",
                if s.review {
                    "DVD titles · Review"
                } else {
                    "DVD titles · Auto"
                },
                if s.review { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 380,
                t + 121,
                88,
                36,
                "lib:catalog",
                "Catalog",
                if !self.lib.plan.duplicates.is_empty() { 2 } else { 0 },
            );
            self.btn(
                c,
                x + 476,
                t + 121,
                88,
                36,
                "lib:formats",
                "Formats",
                0,
            );
            self.btn(
                c,
                x + 572,
                t + 121,
                94,
                36,
                "lib:convert",
                "Convert",
                2,
            );
            self.btn(
                c,
                x + 674,
                t + 121,
                104,
                36,
                "lib:stream",
                "Stream URL",
                2,
            );
            self.btn(
                c,
                right - 118,
                t + 121,
                118,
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
        a.edit.extra.capture_mode = if name == "capture-professional" { "professional" } else { "standard" }.into();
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
    let movie = crate::guided::tests::playback(&data.path, true);
    fs::rename(movie, movies.join("Arrival.2016.mp4")).unwrap();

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
    if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
        let png = crate::snapshot_png::encode(1200, 750, c.data(), &[]);
        fs::write(PathBuf::from(dir).join("playlist-catalog.png"), png).unwrap();
    }
    for expected in [
        "lib:versions",
        "lib:playlists",
        "lib:watch",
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
    a.action("lib:playlists").unwrap();
    assert!(a.page == Page::Operations);
    assert_eq!(a.operation.kind, "library_playlists");
    assert_eq!(a.operation.action, "status");
    a.action("lib:watch").unwrap();
    assert!(a.page == Page::Operations);
    assert_eq!(a.operation.kind, "watch_state");
    assert_eq!(a.operation.action, "continue");
    a.action("op:action:library").unwrap();
    let items = &a.operation.last_response.as_ref().unwrap()["items"];
    assert_eq!(items[0]["source"], serde_json::json!(movies.join("Arrival.2016.mp4")));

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

#[test]
fn library_catalog_search_runs_through_the_engine_and_clears() {
    let _env_lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("library-catalog-search-ui");
    let movies = data.path.join("Movies");
    fs::create_dir_all(&movies).unwrap();
    fs::write(movies.join("Dune.2021.mp4"), b"dune movie content").unwrap();
    fs::write(movies.join("Arrival.2016.mp4"), b"arrival movie content").unwrap();

    // The movie folder lives only in studio.json, the same way a real install
    // carries it, so the catalog root and the search root resolve identically.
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

    // Opening the Library catalog scans the folder and exposes the search
    // field and its button; before any search the button reads "Search".
    a.action("lib:library").unwrap();
    assert!(a.lib.library_view, "Library catalog view must open");
    assert!(!a.lib.search_view, "no search view before a search runs");
    let mut c = Canvas::new(1200, 750);
    a.draw(&mut c);
    for expected in ["lib:edit:library-search", "lib:library-search"] {
        assert!(
            a.hits.iter().any(|h| h.action == expected),
            "missing Library catalog search control {expected}"
        );
    }

    // Typing into the search field routes through the batch-text field into
    // the librarian's query, then the search button runs the same engine the
    // command line and the request surface use.
    a.action("lib:edit:library-search").unwrap();
    assert_eq!(a.lib.field, "library-search");
    a.batch_text("dune");
    assert_eq!(a.lib.search_query, "dune");
    a.action("lib:library-search").unwrap();

    assert!(a.lib.search_view, "the search view must open");
    assert_eq!(a.lib.search_json["matched"].as_u64().unwrap_or(0), 1);
    assert!(
        a.lib.note.contains("1 match(es) for \"dune\""),
        "unexpected search note: {}",
        a.lib.note
    );
    let results = a.lib.search_json["results"]
        .as_array()
        .expect("the search report carries a results array");
    assert_eq!(results.len(), 1);
    let path = results[0]["path"].as_str().unwrap().to_lowercase();
    assert!(path.contains("dune.2021.mp4"), "the Dune row must come back: {path}");

    // After the search runs the button flips to "Clear" and the stats line
    // reports the search instead of the catalog.
    let mut c = Canvas::new(1200, 750);
    a.draw(&mut c);
    assert!(
        a.hits.iter().any(|h| h.action == "lib:library-search"),
        "the search button stays present while the search view is open"
    );

    // Clearing the field and running the button again returns the catalog.
    a.action("lib:edit:library-search").unwrap();
    a.batch_text("");
    assert_eq!(a.lib.search_query, "");
    a.action("lib:library-search").unwrap();
    assert!(!a.lib.search_view, "the search view must close");
    assert_eq!(a.lib.search_json, DiscPlan::Null);
    assert!(
        a.lib.note.contains("Search cleared. Showing the catalog."),
        "unexpected clear note: {}",
        a.lib.note
    );
}

#[test]
fn library_catalog_filters_sort_workers_and_saved_searches_work_end_to_end() {
    use crate::media_pipeline::aac::AacEncoder;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::{H264EncoderConfig, RateControlMode, RealH264Encoder};
    use crate::media_pipeline::mp4::{
        encode_ilst_freeform, encode_ilst_text, AudioTrackSpec, Mp4Writer, SubtitleTrackSpec,
    };
    use crate::media_pipeline::types::{MediaTags, MemoryPolicy};

    let _env_lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("gui-library-search-filters");
    let movies = data.path.join("movies");
    fs::create_dir_all(&movies).unwrap();

    let encode_mp4 = |path: &std::path::Path,
                      title: &str,
                      genre: &str,
                      collection: &str,
                      person: &str,
                      year: &str,
                      audio_lang: [u8; 3],
                      sub_lang: Option<[u8; 3]>| {
        let width = 160usize;
        let height = 120usize;
        let fps = 10u32;
        let frames = 20usize;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(width, height, fps, 400);
        cfg.rate_control = RateControlMode::Cqp { qp: 24 };
        cfg.keyframe_interval = 1;
        cfg.b_frames = 0;
        let mut encoder = RealH264Encoder::with_config(cfg);
        let mut writer = Mp4Writer::create(
            path,
            width as u32,
            height as u32,
            fps,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(encoder.avcc_record());
        let mut ilst = Vec::new();
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9nam", title));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9gen", genre));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9grp", collection));
        ilst.extend_from_slice(&encode_ilst_text(b"\xa9day", year));
        ilst.extend_from_slice(&encode_ilst_freeform("com.apple.iTunes", "DIRECTOR", person));
        writer.set_custom_ilst_body(ilst);

        let aac = AacEncoder::new(48_000, 2, 128);
        let audio_id = writer.add_audio(AudioTrackSpec::aac(
            "Main",
            audio_lang,
            aac.sample_rate,
            aac.channels,
            aac.audio_specific_config(),
        ));
        let sub_id = sub_lang.map(|lang| {
            writer.add_text_subtitle(SubtitleTrackSpec {
                name: "Sub".to_owned(),
                language_iso639_2: lang,
                width: width as u32,
                height: height as u32,
                palette_yuv: [0u8; 64],
                enabled: true,
            })
        });
        let chroma = vec![128u8; (width / 2) * (height / 2)];
        let frame_us = 1_000_000 / u64::from(fps);
        for idx in 0..frames {
            let luma = vec![(32 + (idx * 9) % 180) as u8; width * height];
            let mut batch = encoder.encode_picture(
                &topology,
                &luma,
                &chroma,
                &chroma,
                idx as u64 * frame_us,
                true,
            );
            batch.append(&mut encoder.flush_pictures(&topology));
            for (coded, _) in &batch {
                writer
                    .write_video_sample_at(&coded.avcc_sample, coded.keyframe, 0)
                    .unwrap();
            }
        }
        let samples = ((frames * 48_000) / fps as usize).div_ceil(1024) * 1024;
        let pcm = vec![2048i16; samples * 2];
        for coded in aac.encode_pcm(&pcm, 0) {
            writer.write_audio_sample(audio_id, &coded.data).unwrap();
        }
        if let Some(sid) = sub_id {
            writer.write_subtitle_sample(sid, 100, 900, b"\x00\x04Hola").unwrap();
        }
        writer.finish().unwrap();
    };

    encode_mp4(
        &movies.join("solaris.2022.mp4"),
        "Solaris",
        "Science Fiction",
        "Orbital Series",
        "Andrei Tarkovsky",
        "2022",
        *b"eng",
        Some(*b"spa"),
    );
    encode_mp4(
        &movies.join("amelie.2001.mp4"),
        "Amelie",
        "Comedy",
        "Paris Collection",
        "Jean-Pierre Jeunet",
        "2001",
        *b"fra",
        None,
    );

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

    let assert_clean_layout = |app: &mut App, label: &str| {
        for (w, h) in [(1200, 750), (1600, 1100)] {
            let mut c = Canvas::new(w, h);
            app.draw(&mut c);
            assert!(!app.hits.is_empty(), "{label} had no hits at {w}x{h}");
            for (i, r) in app.hits.iter().enumerate() {
                assert!(
                    r.x >= 0 && r.y >= 0 && c.px(r.x + r.w) <= w && c.px(r.y + r.h) <= h,
                    "{label}: out-of-bounds hit {} at {w}x{h}",
                    r.action
                );
                for b in &app.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x
                            || b.x + b.w <= r.x
                            || r.y + r.h <= b.y
                            || b.y + b.h <= r.y,
                        "{label}: overlapping hits at {w}x{h}: {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
    };

    let mut app = App::new(start(true));
    app.action("lib:open").unwrap();
    app.action("lib:library").unwrap();
    assert_clean_layout(&mut app, "library main view");

    // Inline filter, sort, saved, and reindex controls are directly exposed.
    let mut c = Canvas::new(1200, 750);
    app.draw(&mut c);
    for expected in [
        "lib:library-filters",
        "lib:library-saved",
        "lib:library-filter-format-movie",
        "lib:library-filter-dup",
        "lib:library-sort-field",
        "lib:library-sort-dir",
        "lib:library-reindex",
    ] {
        assert!(
            app.hits.iter().any(|h| h.action == expected),
            "missing inline Library search control {expected}"
        );
    }

    // Open Filters popup, verify zero-overlap layout and all filter/sort/worker fields.
    app.action("lib:library-filters").unwrap();
    assert!(app.lib.search_filters_open);
    assert_clean_layout(&mut app, "library filters popup");
    for expected in [
        "lib:edit:library-search-genre",
        "lib:edit:library-search-collection",
        "lib:edit:library-search-person",
        "lib:edit:library-search-audio-lang",
        "lib:edit:library-search-sub-lang",
        "lib:edit:library-search-codec",
        "lib:edit:library-search-resolution",
        "lib:edit:library-search-year-min",
        "lib:edit:library-search-year-max",
        "lib:edit:library-search-min-dur",
        "lib:edit:library-search-max-dur",
        "lib:edit:library-search-workers",
        "lib:library-sort-field-year",
        "lib:library-sort-dir",
        "lib:library-filters-apply",
    ] {
        assert!(
            app.hits.iter().any(|h| h.action == expected),
            "missing Filters popup control {expected}"
        );
    }

    // Populate filters on the real MP4 metadata, set explicit workers=3, sort by year desc, and apply.
    for (field, value) in [
        ("genre", "Science Fiction"),
        ("collection", "Orbital"),
        ("person", "Tarkovsky"),
        ("audio-lang", "English"),
        ("sub-lang", "Spanish"),
        ("resolution", "160x120"),
        ("codec", "avc1"),
        ("year-min", "2020"),
        ("min-dur", "2"),
        ("workers", "3"),
    ] {
        app.action(&format!("lib:edit:library-search-{field}")).unwrap();
        app.batch_text(value);
    }
    app.action("lib:library-sort-field-year").unwrap();
    app.action("lib:library-sort-dir").unwrap();
    app.action("lib:library-filters-apply").unwrap();

    assert!(!app.lib.search_filters_open);
    assert!(app.lib.search_view);
    assert_eq!(app.lib.search_json["matched"].as_u64(), Some(1));
    assert_eq!(app.lib.search_json["workers"].as_u64(), Some(3));
    assert_eq!(
        app.lib.search_json["results"][0]["title"].as_str(),
        Some("Solaris")
    );
    assert_eq!(
        app.lib.search_json["sort"][0]["field"].as_str(),
        Some("year")
    );
    assert_eq!(
        app.lib.search_json["sort"][0]["direction"].as_str(),
        Some("desc")
    );

    // Save the filtered search via the Saved Searches popup, clear filters, run it back, then delete it.
    app.action("lib:library-saved").unwrap();
    assert!(app.lib.search_saved_open);
    assert_clean_layout(&mut app, "library saved searches popup (empty)");
    app.action("lib:edit:library-saved-name").unwrap();
    app.batch_text("Orbital Sci-Fi");
    app.action("lib:library-saved-save").unwrap();
    assert_eq!(app.lib.search_saved_list.len(), 1);
    assert_clean_layout(&mut app, "library saved searches popup (populated)");

    // Clear all active filters, reopen Saved Searches, and run the saved search.
    app.action("lib:library-search-clear").unwrap();
    assert!(!app.lib.search_view);
    assert_eq!(app.library_search_filter_count(), 0);
    app.action("lib:library-saved").unwrap();
    app.action("lib:library-saved-run:0").unwrap();
    assert!(!app.lib.search_saved_open);
    assert!(app.lib.search_view);
    assert_eq!(app.lib.search_json["matched"].as_u64(), Some(1));
    assert_eq!(
        app.lib.search_json["results"][0]["title"].as_str(),
        Some("Solaris")
    );

    // Delete the saved search and verify it disappears.
    app.action("lib:library-saved").unwrap();
    app.action("lib:library-saved-del:0").unwrap();
    assert!(app.lib.search_saved_list.is_empty());
    app.action("lib:library-saved-close").unwrap();

    // Reindex runs through the same engine with configured workers.
    app.action("lib:library-reindex").unwrap();
    assert!(
        app.lib.note.contains("Reindexed 2 file(s)"),
        "unexpected reindex note: {}",
        app.lib.note
    );
}

#[test]
fn universal_file_converter_gui_layout_and_e2e() {
    let _env_lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("gui-file-converter-e2e");
    let mut app = App::new(start(true));

    // Create a real 24-bit WAV source so GUI converter runs 100% end-to-end without NPU contention.
    let src_wav = data.path.join("master_src.wav");
    let sr = 48_000u32;
    let frames = 24_000usize; // 0.5s stereo
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(sr);
        let s = (0.05 * (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 8_388_607.0).round() as i32;
        pcm.push(s);
        pcm.push(s);
    }
    crate::file_convert::write_wav(&src_wav, sr, 2, 24, &pcm).unwrap();

    // Main page exposes Convert file button and opens converter cleanly with zero overlap.
    let mut main_c = Canvas::new(1200, 750);
    app.draw(&mut main_c);
    assert!(
        app.hits.iter().any(|h| h.action == "open_converter"),
        "Main page must expose Convert file action"
    );
    app.action("open_converter").unwrap();
    assert!(app.page == Page::Library && app.lib.convert_view);

    // Verify clean zero-overlap layout across all viewports for BOTH Video (MKV) and Audio (FLAC) panels.
    for fmt_idx in [1usize, 3usize] {
        app.action(&format!("lib:convert-fmt:{fmt_idx}")).unwrap();
        for (w, h) in [(920, 610), (1200, 750), (1600, 1100), (1920, 1080)] {
            let mut c = Canvas::new(w, h);
            app.draw(&mut c);
            assert!(!app.hits.is_empty());
            for (i, r) in app.hits.iter().enumerate() {
                assert!(r.w >= 24 && r.h >= 24, "tiny hit {}", r.action);
                assert!(
                    r.x >= 0 && r.y >= 0 && c.px(r.x + r.w) <= w && c.px(r.y + r.h) <= h,
                    "out-of-bounds hit {} at {w}x{h}",
                    r.action
                );
                for b in &app.hits[i + 1..] {
                    assert!(
                        r.x + r.w <= b.x
                            || b.x + b.w <= r.x
                            || r.y + r.h <= b.y
                            || b.y + b.h <= r.y,
                        "converter overlap at {w}x{h} (fmt {fmt_idx}): {} vs {}",
                        r.action,
                        b.action
                    );
                }
            }
        }
    }

    // Run real GUI conversion: 24-bit WAV -> 24-bit compressed FLAC @ -16 LUFS EBU R128!
    for mode in ["performance", "yolo", "standard"] {
        let action = format!("cfg:set:memory_budget.mode:{mode}");
        assert!(app.hits.iter().any(|h| h.action == action));
        app.action(&action).unwrap();
        assert_eq!(crate::memory_budget::shared_config().mode.key(), mode);
        assert_eq!(app.studio_settings.get_text("memory_budget.mode").unwrap(), mode);
    }
    // Verify converter UI exposes and applies worker and I/O chunk settings while keeping YOLO uncapped.
    for required in [
        "lib:convert-workers-dec",
        "lib:convert-workers-inc",
        "cfg:set:compute.parallel_encodes:0",
        "cfg:set:compute.parallel_encodes:1",
        "cfg:set:compute.io_chunk_bytes:0",
        "cfg:set:compute.io_chunk_bytes:262144",
    ] {
        assert!(
            app.hits.iter().any(|h| h.action == required),
            "Converter UI must expose {required}"
        );
    }
    app.action("cfg:set:memory_budget.mode:performance").unwrap();
    app.action("cfg:set:compute.parallel_encodes:1").unwrap();
    app.action("cfg:set:compute.io_chunk_bytes:262144").unwrap();
    assert_eq!(app.studio_settings.get_int("compute.parallel_encodes").unwrap(), 1);
    assert_eq!(app.studio_settings.get_int("compute.io_chunk_bytes").unwrap(), 262_144);
    let perf_profile = crate::conversion_resources::Profile::current(crate::memory_budget::shared_config());
    assert_eq!(perf_profile.workers, 1);
    assert_eq!(perf_profile.io_bytes, 262_144);
    app.action("lib:convert-workers-inc").unwrap();
    assert_eq!(app.studio_settings.get_int("compute.parallel_encodes").unwrap(), 2);
    assert_eq!(
        crate::conversion_resources::Profile::current(crate::memory_budget::shared_config()).workers,
        2
    );
    app.action("lib:convert-workers-dec").unwrap();
    assert_eq!(app.studio_settings.get_int("compute.parallel_encodes").unwrap(), 1);
    app.action("cfg:set:memory_budget.mode:yolo").unwrap();
    let yolo_profile = crate::conversion_resources::Profile::current(crate::memory_budget::shared_config());
    assert_eq!(yolo_profile.workers, crate::memory_budget::host_cpu_cores());
    assert_eq!(yolo_profile.io_bytes, crate::memory_budget::YOLO_DELIVERY_CHUNK_BYTES);
    app.action("cfg:set:compute.parallel_encodes:0").unwrap();
    app.action("cfg:set:compute.io_chunk_bytes:0").unwrap();
    app.action("cfg:set:memory_budget.mode:standard").unwrap();
    app.lib.convert_src = src_wav.display().to_string();
    app.action("lib:convert-fmt:3").unwrap(); // FLAC
    app.action("lib:convert-bits:24").unwrap();
    app.action("lib:convert-lufs:1").unwrap(); // -16 LUFS
    let expected_flac = PathBuf::from(&app.lib.convert_out);
    assert_eq!(
        expected_flac.extension().and_then(|e| e.to_str()),
        Some("flac")
    );
    app.action("lib:convert-run").unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while app.lib.convert_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        app.lib.convert_job.is_none(),
        "GUI conversion timed out: {}",
        app.lib.note
    );
    assert!(
        app.lib.note.starts_with("Done"),
        "GUI conversion failed: {}",
        app.lib.note
    );
    assert!(expected_flac.is_file(), "FLAC output missing");
    let (dsr, dch, dbps, dec) =
        crate::file_convert::decode_flac(&fs::read(&expected_flac).unwrap()).unwrap();
    assert_eq!((dsr, dch, dbps), (48_000, 2, 24));
    assert_eq!(dec.len(), frames * 2);
}

#[test]
fn batch_convert_gui_receipt_reports_routed_save_location() {
    let _env_lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("gui-batch-save-locations");
    let src_dir = data.path.join("src");
    let requested_out = data.path.join("requested-out");
    let routed_audio = data.path.join("routed-audio");
    fs::create_dir_all(&src_dir).unwrap();
    fs::create_dir_all(&requested_out).unwrap();
    fs::create_dir_all(&routed_audio).unwrap();

    let sr = 48_000u32;
    let frames = 4_800usize;
    let mut pcm = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(sr);
        let s =
            (0.05 * (2.0 * std::f64::consts::PI * 440.0 * t).sin() * 8_388_607.0).round() as i32;
        pcm.push(s);
        pcm.push(s);
    }
    crate::file_convert::write_wav(&src_dir.join("Alpha.wav"), sr, 2, 24, &pcm).unwrap();
    crate::file_convert::write_wav(&src_dir.join("Beta.wav"), sr, 2, 24, &pcm).unwrap();

    let configure = serde_json::json!({
        "action": "configure",
        "audio_dir": routed_audio.display().to_string(),
        "video_dir": "",
    });
    crate::engine_cli::run_operation("save_locations", configure.clone(), &configure, None)
        .unwrap();

    let mut app = App::new(start(true));
    app.action("open_converter").unwrap();
    app.lib.convert_src = src_dir.display().to_string();
    app.action("lib:convert-fmt:3").unwrap(); // FLAC (audio-only)
    app.lib.convert_out = requested_out.display().to_string();

    app.action("lib:convert-run").unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while app.lib.convert_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        app.lib.convert_job.is_none(),
        "GUI batch conversion timed out: {}",
        app.lib.note
    );
    let routed_str = routed_audio.display().to_string();
    let requested_str = requested_out.display().to_string();
    assert!(
        app.lib.note.contains(&routed_str) && !app.lib.note.contains(&requested_str),
        "GUI batch note must report routed save location, not requested folder: {}",
        app.lib.note
    );
    assert!(
        app.status.contains(&routed_str) && !app.status.contains(&requested_str),
        "GUI batch status must report routed save location, not requested folder: {}",
        app.status
    );
    assert!(routed_audio.join("Alpha.flac").is_file());
    assert!(routed_audio.join("Beta.flac").is_file());
    assert!(fs::read_dir(&requested_out).unwrap().next().is_none());

    // Running the same batch again never overwrites and notes the renames.
    app.action("lib:convert-run").unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while app.lib.convert_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(20));
    }
    assert!(
        app.lib.note.contains(&routed_str) && app.lib.note.contains("(2 renamed)"),
        "second GUI batch note should report routed folder and renames: {}",
        app.lib.note
    );
    assert!(routed_audio.join("Alpha (2).flac").is_file());
    assert!(routed_audio.join("Beta (2).flac").is_file());
}

#[test]
fn direct_stream_capture_gui_opens_and_captures_live_hls_into_organized_library() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let tmp = std::env::temp_dir().join(format!(
        "disc-lib-stream-gui-e2e-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::create_dir_all(&tmp);

    // Local loopback HLS VOD server serving a 1-segment clear MPEG-TS episode.
    let localhost = std::net::Ipv4Addr::LOCALHOST;
    let listener = TcpListener::bind((localhost, 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv_thread = thread::spawn(move || {
        let mut ts_seg = vec![0u8; 188 * 2];
        ts_seg[0] = 0x47;
        ts_seg[1] = 0x41;
        ts_seg[2] = 0x00;
        ts_seg[3] = 0x10;
        ts_seg[188] = 0x47;
        ts_seg[189] = 0x01;
        ts_seg[190] = 0x00;
        ts_seg[191] = 0x11;
        let playlist: &[u8] =
            b"#EXTM3U\n#EXT-X-TARGETDURATION:4\n#EXTINF:4,\nseg0.ts\n#EXT-X-ENDLIST\n";
        for _ in 0..2 {
            let Ok((mut s, _)) = listener.accept() else {
                break;
            };
            let mut req = [0u8; 2048];
            let n = s.read(&mut req).unwrap_or(0);
            let head = String::from_utf8_lossy(&req[..n]);
            let (ct, body): (&str, &[u8]) = if head.contains("GET /seg0.ts") {
                ("video/mp2t", &ts_seg)
            } else {
                ("application/vnd.apple.mpegurl", playlist)
            };
            let http_ver = ["HTTP/1", "1"].join(".");
            let resp = format!(
                "{http_ver} 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
            let _ = s.write_all(body);
        }
    });

    let mut app = App::new(0);
    let mut canvas = Canvas::new(1200, 760);
    app.draw(&mut canvas);
    assert!(
        app.hits.iter().any(|h| h.action == "open_stream_capture"),
        "Main page must expose Stream URL action"
    );

    app.action("open_stream_capture").unwrap();
    assert!(app.page == Page::Library);
    assert!(app.lib.stream_view);
    // Verify zero overlapping hitboxes across all 4 segmented Stream Capture tabs.
    for tab in [1usize, 2, 3, 0] {
        app.action(&format!("lib:stream-tab:{tab}")).unwrap();
        app.draw(&mut canvas);
        for i in 0..app.hits.len() {
            for j in (i + 1)..app.hits.len() {
                let a = &app.hits[i];
                let b = &app.hits[j];
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "Overlapping Stream Capture tab {tab} UI hitboxes: '{}' and '{}'",
                    a.action, b.action
                );
            }
        }
    }

    app.lib.stream_url = format!("http://{localhost}:{port}/live.m3u8");
    app.lib.stream_title = "Cosmos S01E01".into();
    app.lib.stream_out = tmp.display().to_string();
    app.action("lib:stream-res:1080").unwrap();
    app.action("lib:stream-run").unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    while app.lib.stream_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(20));
    }
    srv_thread.join().unwrap();
    assert!(app.lib.stream_job.is_none(), "Stream GUI job timed out");
    assert!(
        app.lib.note.starts_with("Done"),
        "Stream GUI capture failed: {}",
        app.lib.note
    );
    assert_eq!(app.lib.stream_outputs.len(), 1);
    assert!(app.lib.stream_outputs[0].is_file());
    assert!(
        app.lib.stream_outputs[0]
            .display()
            .to_string()
            .contains("Season 01"),
        "TV stream must organize into Season 01 folder: {:?}",
        app.lib.stream_outputs[0]
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn audio_resync_gui_view_has_zero_overlap_and_runs_lossless_resync() {
    let tmp = std::env::temp_dir().join(format!(
        "disc-resync-gui-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    fs::create_dir_all(&tmp).unwrap();
    let src_mp4 = tmp.join("movie.mp4");
    {
        use crate::media_pipeline::{ac3, compute, h264, mp4, types};
        let topo = compute::ComputeTopology::discover(types::MemoryPolicy::Standard, false);
        let mut enc = h264::RealH264Encoder::with_config(h264::H264EncoderConfig::new(64, 48, 25, 500));
        let mut w = mp4::Mp4Writer::create(&src_mp4, 64, 48, 25, &types::MediaTags::default(), &[]).unwrap();
        w.set_video_config(enc.avcc_record());
        let y = vec![80u8; 64 * 48];
        let uv = vec![128u8; 32 * 24];
        for i in 0..10u64 {
            let (s, _) = enc.encode_yuv420p(&topo, &y, &uv, &uv, i * 40_000, i == 0);
            w.write_video_sample(&s.avcc_sample, s.keyframe).unwrap();
        }
        let a = w.add_audio(mp4::AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
        let stream = ac3::generate_ac3_stream(12, ac3::Ac3Role::Main);
        for f in ac3::split_syncframes(&stream).frames {
            w.set_audio_frame_samples(a, 1536);
            w.write_audio_sample(a, &f).unwrap();
        }
        w.finish().unwrap();
    }

    let mut app = App::new(0);
    app.action("lib:resync").unwrap();
    assert!(app.page == Page::Library && app.lib.resync_view);
    let mut canvas = Canvas::new(1200, 760);
    app.draw(&mut canvas);
    for i in 0..app.hits.len() {
        for j in (i + 1)..app.hits.len() {
            let a = &app.hits[i];
            let b = &app.hits[j];
            let overlap = a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
            assert!(
                !overlap,
                "Overlapping Audio Resync UI hitboxes: '{}' and '{}'",
                a.action, b.action
            );
        }
    }

    app.lib.resync_src = src_mp4.display().to_string();
    app.action("lib:resync-nudge:100").unwrap();
    app.action("lib:resync-nudge:25").unwrap();
    assert_eq!(app.lib.resync_offset_ms, 125);
    app.action("lib:resync-run").unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while app.lib.resync_job.is_some() && Instant::now() < deadline {
        app.poll();
        thread::sleep(Duration::from_millis(20));
    }
    assert!(app.lib.resync_job.is_none(), "Audio Resync GUI job timed out");
    assert!(app.lib.note.starts_with("Done"), "Audio Resync failed: {}", app.lib.note);
    let synced_copy = tmp.join("movie-synced.mp4");
    assert!(synced_copy.is_file());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn library_filter_nfo_credits_label_fits_at_min_and_large_window_sizes() {
    let _env_lock = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("gui-nfo-small-window-label");
    let mut app = App::new(start(true));
    app.page = Page::Library;
    app.lib.library_view = true;
    app.lib.search_filters_open = true;

    let sizes = [
        (640, 480),
        (800, 600),
        (1200, 750),
        (1440, 900),
        (1920, 1080),
        (2560, 1440),
    ];

    for (w, h) in sizes {
        let mut c = Canvas::new(w, h);
        app.draw(&mut c);

        // Every control hit must remain in bounds and pairwise non-overlapping.
        assert!(!app.hits.is_empty(), "filters popup had no hits at {w}x{h}");
        for (i, r) in app.hits.iter().enumerate() {
            assert!(
                r.x >= 0 && r.y >= 0 && c.px(r.x + r.w) <= w && c.px(r.y + r.h) <= h,
                "filters popup out-of-bounds hit {} at {w}x{h}",
                r.action
            );
            for b in &app.hits[i + 1..] {
                assert!(
                    r.x + r.w <= b.x
                        || b.x + b.w <= r.x
                        || r.y + r.h <= b.y
                        || b.y + b.h <= r.y,
                    "filters popup overlapping hits at {w}x{h}: {} vs {}",
                    r.action,
                    b.action
                );
            }
        }

        let dup_no = app
            .hits
            .iter()
            .find(|r| r.action == "lib:library-filter-dup-no")
            .expect("Unique only button present");
        let nfo_default = app
            .hits
            .iter()
            .find(|r| r.action == "lib:library-filter-nfo-default")
            .expect("NFO default button present");
        let nfo_on = app
            .hits
            .iter()
            .find(|r| r.action == "lib:library-filter-nfo-on")
            .expect("NFO Include button present");
        let nfo_off = app
            .hits
            .iter()
            .find(|r| r.action == "lib:library-filter-nfo-off")
            .expect("NFO Skip NFO button present");

        let log_w = (c.w as f32 / c.scale + 1e-4) as i32;
        let log_h = (c.h as f32 / c.scale + 1e-4) as i32;
        let sw = (log_w - 44).min(960);
        let sh = (log_h - 36).min(770);
        let l = (log_w - sw) / 2;
        let t = (log_h - sh) / 2;
        let x = l + 26;
        let span = sw - 52;
        let right = x + span;
        let dup_end_x = dup_no.x + dup_no.w + 8;

        let (label_x, label_w, buttons_x) =
            App::library_filter_nfo_layout(&mut c, dup_end_x, right, &[110, 78, 86]);

        // Label sits cleanly between "Unique only" and "Setting (On/Off)" with zero overlap,
        // and all three NFO buttons stay within the panel's right edge.
        assert!(
            label_x > dup_no.x + dup_no.w,
            "NFO files label overlaps Unique only button at {w}x{h}"
        );
        assert!(
            label_x + label_w < nfo_default.x,
            "NFO files label overlaps Setting button at {w}x{h}"
        );
        assert_eq!(buttons_x, nfo_default.x, "button start mismatch at {w}x{h}");
        assert!(
            nfo_default.x + nfo_default.w < nfo_on.x
                && nfo_on.x + nfo_on.w < nfo_off.x
                && nfo_off.x + nfo_off.w <= right,
            "NFO filter buttons out of panel bounds at {w}x{h}"
        );

        // Measured platform font width must fit completely inside the rendered label box.
        let measured_px = c.text_size("NFO files", span, 13, true).0;
        let box_px = c.px(label_x + label_w) - c.px(label_x);
        assert!(
            box_px >= measured_px,
            "NFO files label clipped at {w}x{h}: box={box_px}px < measured={measured_px}px"
        );

        // Pixel-level proof against an unconstrained wide render: if the label were
        // ellipsized (e.g. "NFO fi…") or overlapped by another control, pixels would differ.
        let mut reference = Canvas::new(w, h);
        reference.data().fill(PANEL);
        reference.txt(label_x, t + 100, 400, "NFO files", 13, true, CYAN);

        let rx0 = c.px(label_x).max(0);
        let rx1 = c.px(label_x + label_w).min(w);
        let ry0 = c.px(t + 100).max(0);
        let ry1 = c.px(t + 100 + 21).min(h);
        let wide_x1 = reference.px(label_x + 400).min(w);
        c.flush();
        reference.flush();
        {
            let actual_px = c.data();
            let ref_px = reference.data();
            let mut lit_pixels = 0usize;
            let mut mismatched = 0usize;
            for py in ry0..ry1 {
                let row = (py * w) as usize;
                for px in rx0..rx1 {
                    let a = actual_px[row + px as usize];
                    let r = ref_px[row + px as usize];
                    if r != PANEL {
                        lit_pixels += 1;
                    }
                    if a != r {
                        mismatched += 1;
                    }
                }
                for px in rx1..wide_x1 {
                    assert_eq!(
                        ref_px[row + px as usize],
                        PANEL,
                        "unconstrained NFO files glyph extended past label box at {w}x{h} (px={px}, rx1={rx1})"
                    );
                }
            }
            assert!(
                lit_pixels > 0,
                "expected visible NFO files pixels at {w}x{h}"
            );
            assert_eq!(
                mismatched, 0,
                "NFO files pixels differed from unconstrained render at {w}x{h} ({mismatched} mismatches)"
            );
        }

        if let Some(dir) = std::env::var_os("DISC_NFO_FILTER_SNAPSHOT_DIR") {
            let out_dir = PathBuf::from(dir);
            fs::create_dir_all(&out_dir).unwrap();
            let path = out_dir.join(format!("library-filters-{w}x{h}.png"));
            c.save_snapshot(
                path.to_str().unwrap(),
                &format!("Library filters {w}x{h}"),
            );
        }
    }
}
