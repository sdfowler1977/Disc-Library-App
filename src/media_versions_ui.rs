// Library version browser within the shared Operations page.
#[derive(Default)]
struct VersionBrowser {
    defaults: OperationValue,
    selected: BTreeSet<String>,
    expanded: BTreeSet<usize>,
    details: Option<usize>,
    options: bool,
    groups_only: bool,
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Drop for VersionBrowser {
    fn drop(&mut self) {
        if let Some(flag) = &self.cancel {
            flag.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

fn version_rows(
    response: &OperationValue,
) -> impl Iterator<Item = (usize, &OperationValue, Option<&OperationValue>)> {
    let groups = response["groups"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|group| {
            group["members"]
                .as_array()
                .into_iter()
                .flatten()
                .map(move |member| (member, Some(group)))
        });
    let singles = response["singles"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| (row, None));
    groups
        .chain(singles)
        .enumerate()
        .map(|(index, (row, group))| (index, row, group))
}

fn version_quality(row: &OperationValue) -> String {
    let container = row["container"].as_str().unwrap_or_default();
    let mut parts = vec![container.to_uppercase()];
    let video = &row["video"];
    if video.is_object() {
        parts.push(format!(
            "{} × {}  {}  {}-bit",
            video["width"],
            video["height"],
            video["codec"].as_str().unwrap_or_default(),
            video["bit_depth"]
        ));
    }
    if let Some(track) = row["audio_tracks"].get(0) {
        let mut sound = vec![];
        if let Some(codec) = track["codec"]
            .as_str()
            .filter(|s| !s.eq_ignore_ascii_case(container))
        {
            sound.push(codec.to_uppercase());
        }
        for (key, suffix) in [
            ("sample_rate", " Hz"),
            ("bit_depth", "-bit"),
            ("channels", " ch"),
        ] {
            if let Some(value) = track[key].as_u64().filter(|&v| v > 0) {
                sound.push(format!("{value}{suffix}"));
            }
        }
        if !sound.is_empty() {
            parts.push(sound.join("  "));
        }
    }
    parts.push(format!(
        "{} kb/s",
        row["bitrate_bps"]
            .as_u64()
            .unwrap_or_default()
            .div_ceil(1000)
    ));
    parts.join("   ·   ")
}

fn version_details(row: &OperationValue, group: Option<&OperationValue>) -> Vec<String> {
    let mut lines = vec![];
    let mut identity = ["title", "artist"]
        .into_iter()
        .filter_map(|field| {
            row[field]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .collect::<Vec<_>>();
    if let Some(year) = row["year"].as_u64() {
        identity.push(year.to_string());
    }
    if !identity.is_empty() {
        push_wrapped(&mut lines, identity.join("   ·   "));
    }
    push_wrapped(
        &mut lines,
        row["path"].as_str().unwrap_or_default().to_string(),
    );
    push_wrapped(&mut lines, version_quality(row));
    lines.push(format!(
        "{} ms    ·    {} bytes    ·    {} bps",
        row["duration_ms"], row["bytes"], row["bitrate_bps"]
    ));
    if let Some(g) = group {
        let fields = g["differences"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(OperationValue::as_str)
            .map(|s| match s {
                "duration_ms" => "duration".to_owned(),
                "bitrate_bps" => "bitrate".to_owned(),
                "bytes" => "file size".to_owned(),
                _ => s.replace('_', " "),
            })
            .collect::<Vec<_>>()
            .join(", ");
        if !fields.is_empty() {
            push_wrapped(&mut lines, format!("Differences    {fields}"));
        }
    }
    if row["video"].is_object() {
        let v = &row["video"];
        lines.push(format!(
            "Video    {} frames    ·    {}/{} fps    ·    {}",
            v["frame_count"],
            v["fps"][0],
            v["fps"][1],
            if v["interlaced"] == true {
                "Interlaced"
            } else {
                "Progressive"
            }
        ));
    }
    for (key, kind) in [("audio_tracks", "Audio"), ("subtitle_tracks", "Subtitle")] {
        for (i, track) in row[key].as_array().into_iter().flatten().enumerate() {
            let mut parts = vec![format!("{kind} {}", i + 1)];
            for field in ["language", "name", "codec"] {
                if let Some(text) = track[field].as_str().filter(|s| !s.is_empty()) {
                    parts.push(text.into());
                }
            }
            for (key, unit) in [
                ("channels", "ch"),
                ("sample_rate", "Hz"),
                ("bit_depth", "bit"),
            ] {
                if let Some(n) = track[key].as_u64() {
                    parts.push(format!("{n} {unit}"));
                }
            }
            if track["default"] == true {
                parts.push("Default".into());
            }
            push_wrapped(&mut lines, parts.join("   ·   "));
        }
    }
    if let Some(error) = row["audio_warning"].as_str() {
        push_wrapped(&mut lines, format!("Audio analysis unavailable    {error}"));
    }
    if let Some(reference) = row["comparison"]["reference"].as_str() {
        let mut parts = vec![];
        if row["comparison"]["metadata"] == true {
            parts.push("Matching tags".to_owned());
        }
        for (key, kind) in [("audio_percent", "Audio"), ("visual_percent", "Picture")] {
            if let Some(score) = row["comparison"][key].as_f64() {
                parts.push(format!("{kind} {score:.1}%"));
            }
        }
        push_wrapped(
            &mut lines,
            format!(
                "{}    ·    Compared with {reference}",
                parts.join("   ·   ")
            ),
        );
    }
    lines
}

impl App {
    fn version_folder_change(&mut self) {
        let panel = &mut self.operation;
        if panel
            .last_response
            .as_ref()
            .is_some_and(|r| r["root"].as_str() != Some(panel.field("root")))
        {
            panel.last_response = None;
            panel.result.clear();
            panel.versions.selected.clear();
            panel.versions.expanded.clear();
            panel.versions.details = None;
            panel.job_page = 0;
            if !matches!(panel.action, "scan" | "list") {
                panel.action = "scan";
            }
        }
    }

    fn version_action(&mut self, command: &str) -> R<()> {
        if self.operation.kind != "media_version_grouping" {
            return Err("Open Media versions first".into());
        }
        let panel = &mut self.operation;
        if command == "cancel" {
            if let Some(cancel) = &panel.versions.cancel {
                cancel.store(true, std::sync::atomic::Ordering::Release);
                panel.result = "Cancelling…".into();
            }
            return Ok(());
        }
        if panel.running {
            return Ok(());
        }
        panel.editing = "";
        panel.dynamic_editing.clear();
        match command {
            "options" => {
                panel.action = "scan";
                panel.versions.options = !panel.versions.options;
                panel.versions.details = None;
            }
            "only" => {
                panel.versions.groups_only = !panel.versions.groups_only;
                panel.job_page = 0;
            }
            "clear" => panel.versions.selected.clear(),
            "back" => {
                panel.versions.details = None;
                panel.job_page = 0;
            }
            "warnings" => {
                panel.versions.details = Some(usize::MAX);
                panel.job_page = 0;
            }
            _ => {
                let (action, n) = command.split_once(':').ok_or("Choose a media version")?;
                let index = n.parse::<usize>().map_err(|_| "Invalid version row")?;
                let response = panel
                    .last_response
                    .as_ref()
                    .ok_or("Load the library first")?;
                let (_, row, group) = version_rows(response)
                    .nth(index)
                    .ok_or("Choose a current media file")?;
                let path = row["path"].as_str().ok_or("Missing file path")?;
                match action {
                    "expand" if group.is_some() => {
                        if !panel.versions.expanded.remove(&index) {
                            panel.versions.expanded.insert(index);
                        }
                    }
                    "select" => {
                        if !panel.versions.selected.remove(path) {
                            panel.versions.selected.insert(path.into());
                        }
                    }
                    "detail" => {
                        panel.versions.details = Some(index);
                        panel.job_page = 0;
                    }
                    "preview" if row["video"].is_object() => {
                        panel.preview = Some(PathBuf::from(path));
                        panel.previewing = true;
                        self.preview();
                    }
                    _ => return Err("Invalid version selection".into()),
                }
            }
        }
        Ok(())
    }

    fn draw_versions(&mut self, c: &mut Canvas, x: i32, w: i32, bottom: i32) {
        self.version_folder_change();
        let action = self.operation.action;
        let running = self.operation.running;
        let options = self.operation.versions.options;
        let labels = [
            ("scan", "Scan"),
            ("list", "Saved"),
            ("group", "Group"),
            ("ungroup", "Ungroup"),
            ("prefer", "Prefer"),
            ("restore", "Automatic"),
        ];
        let col = (w + 6) / labels.len() as i32;
        for (i, (key, label)) in labels.into_iter().enumerate() {
            let command = format!("op:action:{key}");
            self.btn(
                c,
                x + col * i as i32,
                218,
                col - 6,
                34,
                if running { "" } else { &command },
                label,
                if key == action { 2 } else { 0 },
            );
        }
        self.operation_field(c, x, 261, w - 360, "root", "Library folder");
        self.btn(
            c,
            x + w - 348,
            283,
            154,
            35,
            if running { "" } else { "op:versions:options" },
            if options {
                "Hide settings"
            } else {
                "Scan settings"
            },
            if options { 2 } else { 0 },
        );
        let selected = self.operation.versions.selected.len();
        let (submit, ready) = match action {
            "scan" => ("Scan files", true),
            "list" => ("Load saved", true),
            "group" => ("Group selected", selected >= 2),
            "ungroup" => ("Ungroup selected", selected > 0),
            "prefer" => ("Set preferred", selected == 1),
            _ => ("Restore selected", selected > 0),
        };
        self.btn(
            c,
            x + w - 184,
            283,
            184,
            35,
            if running {
                "op:versions:cancel"
            } else if ready {
                "op:execute"
            } else {
                ""
            },
            if running { "Cancel" } else { submit },
            if running || ready { 1 } else { 3 },
        );
        if options {
            let col = (w + 12) / 3;
            for (i, (key, label)) in [
                ("similarity_percent", "Minimum match (%)"),
                ("tagged_percent", "Matching title (%)"),
                ("tolerance_ms", "Duration tolerance (ms)"),
                ("samples", "Samples per recording"),
                ("workers", "CPU workers (0 for auto)"),
            ]
            .into_iter()
            .enumerate()
            {
                self.operation_field(
                    c,
                    x + i as i32 % 3 * col,
                    345 + i as i32 / 3 * 78,
                    col - 12,
                    key,
                    label,
                );
            }
            let recursive = self.operation.effective_bool("recursive");
            self.btn(
                c,
                x + 2 * col,
                445,
                col - 12,
                35,
                "op:toggle:recursive",
                if recursive {
                    "Include subfolders"
                } else {
                    "This folder only"
                },
                if recursive { 2 } else { 0 },
            );
            c.txt(x,501,w,"Matching titles use their own threshold. Each file needs matching pictures or audio.",14,false,SOFT);
            return;
        }
        let Some(response) = self.operation.last_response.as_ref() else {
            let message = if self.operation.result.is_empty() {
                "Scan a folder to compare recordings or load saved groups."
            } else {
                &self.operation.result
            };
            let mut lines = vec![];
            push_wrapped(&mut lines, message.to_string());
            for (i, line) in lines
                .iter()
                .take(((bottom - 342) / 22).max(1) as usize)
                .enumerate()
            {
                c.txt(
                    x,
                    342 + i as i32 * 22,
                    w,
                    line,
                    15,
                    false,
                    if message.starts_with("Error") {
                        AMBER
                    } else {
                        SOFT
                    },
                );
            }
            return;
        };
        if let Some(index) = self.operation.versions.details {
            let mut lines = vec![];
            let mut video = false;
            if index == usize::MAX {
                for warning in response["warnings"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(OperationValue::as_str)
                {
                    push_wrapped(&mut lines, warning.to_string());
                }
            } else if let Some((_, row, group)) = version_rows(response).nth(index) {
                lines = version_details(row, group);
                video = row["video"].is_object();
            }
            self.btn(c, x, 335, 152, 32, "op:versions:back", "Back to files", 0);
            if video {
                self.btn(
                    c,
                    x + 164,
                    335,
                    124,
                    32,
                    &format!("op:versions:preview:{index}"),
                    "Preview",
                    0,
                );
            }
            let per = ((bottom - 381) / 22).max(1) as usize;
            self.version_pages(c, x + w, 336, lines.len(), per);
            for (i, line) in lines
                .iter()
                .skip(self.operation.job_page * per)
                .take(per)
                .enumerate()
            {
                c.txt(x, 381 + i as i32 * 22, w, line, 14, false, SOFT);
            }
            return;
        }
        let count = response["warnings"].as_array().map_or(0, Vec::len);
        let only = self.operation.versions.groups_only;
        let per = ((bottom - 391) / 66).max(1) as usize;
        let mut first = 0;
        let rows: Vec<_> = version_rows(response)
            .filter(|(index, row, group)| {
                if let Some(group) = group {
                    if group["preferred"] == row["path"] {
                        first = *index;
                    }
                    *index == first || self.operation.versions.expanded.contains(&first)
                } else {
                    !only
                }
            })
            .collect();
        let page = self
            .operation
            .job_page
            .min(rows.len().saturating_sub(1) / per);
        let total = rows.len();
        let shown: Vec<_> = rows
            .into_iter()
            .skip(page * per)
            .take(per)
            .map(|(index, row, group)| {
                let path = row["path"].as_str().unwrap_or_default();
                let member = group.is_some_and(|g| g["preferred"] != row["path"]);
                let name = std::path::Path::new(path)
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy();
                let origin = group.unwrap_or(row)["origin"].as_str().unwrap_or_default();
                let title = match group {
                    Some(_) if member => format!("Alternative    ·    {name}"),
                    Some(_) => format!("Preferred    ·    {name}"),
                    None if origin == "detached" => format!("Separate    ·    {name}"),
                    None => name.into_owned(),
                };
                let size = group
                    .and_then(|g| g["members"].as_array())
                    .map_or(0, Vec::len);
                (
                    index,
                    title,
                    version_quality(row),
                    self.operation.versions.selected.contains(path),
                    size,
                    member,
                    origin == "manual",
                )
            })
            .collect();
        let summary = format!("{}   ·   {selected} selected", self.operation.result);
        c.txt(
            x,
            339,
            w - if count > 0 { 550 } else { 408 },
            &summary,
            14,
            true,
            CYAN,
        );
        if count > 0 {
            self.btn(
                c,
                x + w - 540,
                330,
                132,
                32,
                "op:versions:warnings",
                &format!("{count} skipped"),
                0,
            );
        }
        self.btn(
            c,
            x + w - 400,
            330,
            132,
            32,
            "op:versions:only",
            "Groups only",
            if only { 2 } else { 0 },
        );
        self.btn(c, x + w - 260, 330, 80, 32, "op:versions:clear", "Clear", 0);
        self.version_pages(c, x + w, 330, total, per);
        let help = match action {
            "prefer" => "Select one version to show first.",
            "group" => "Select two or more files. Only those files will form the new group.",
            "ungroup" => "Selected files stay separate on later scans.",
            "restore" => "Selected files return to automatic grouping and quality order.",
            _ if total == 0 => "No saved versions in this view. Scan files or show all files.",
            _ => "Expand a group to compare versions. Selections carry across pages.",
        };
        c.txt(x, 369, w, help, 13, false, SOFT);
        for (i, (index, title, quality, on, size, member, manual)) in shown.into_iter().enumerate()
        {
            let y = 391 + i as i32 * 66;
            let inset = if member { 20 } else { 0 };
            c.panel(
                x + inset,
                y,
                w - inset,
                60,
                10,
                if on { CYAN_DIM } else { CHROME },
                if on { CYAN } else { LINE },
            );
            self.btn(
                c,
                x + 10 + inset,
                y + 12,
                100,
                36,
                &format!("op:versions:select:{index}"),
                if on { "Selected" } else { "Select" },
                if on { 2 } else { 0 },
            );
            c.txt(
                x + 123 + inset,
                y + 8,
                w - 385 - inset,
                &title,
                15,
                true,
                WHITE,
            );
            c.txt(
                x + 123 + inset,
                y + 32,
                w - 385 - inset,
                &quality,
                13,
                false,
                SOFT,
            );
            if !member && size > 1 {
                let open = self.operation.versions.expanded.contains(&index);
                let label = if open {
                    "Collapse".into()
                } else if manual {
                    format!("{size} linked")
                } else {
                    format!("{size} versions")
                };
                self.btn(
                    c,
                    x + w - 244,
                    y + 12,
                    140,
                    36,
                    &format!("op:versions:expand:{index}"),
                    &label,
                    if open { 2 } else { 0 },
                );
            }
            self.btn(
                c,
                x + w - 96,
                y + 12,
                84,
                36,
                &format!("op:versions:detail:{index}"),
                "Details",
                0,
            );
        }
    }

    fn version_pages(&mut self, c: &mut Canvas, right: i32, y: i32, total: usize, per: usize) {
        let pages = total.div_ceil(per).max(1);
        let page = self.operation.job_page.min(pages - 1);
        self.operation.job_page = page;
        let previous = format!("op:jobs:{}", page.saturating_sub(1));
        let next = format!("op:jobs:{}", page + 1);
        c.txt(
            right - 165,
            y + 8,
            68,
            &format!("{} / {pages}", page + 1),
            14,
            false,
            SOFT,
        );
        self.btn(
            c,
            right - 94,
            y,
            44,
            32,
            if page > 0 { &previous } else { "" },
            "‹",
            0,
        );
        self.btn(
            c,
            right - 44,
            y,
            44,
            32,
            if page + 1 < pages { &next } else { "" },
            "›",
            0,
        );
    }
}

#[cfg(test)]
mod media_version_grouping_gui {
    use super::*;
    mod fixtures {
        include!("../tests/support/version_media.rs");
    }

    fn wait(app: &mut App, canvas: &mut Canvas) {
        let end = Instant::now() + Duration::from_secs(60);
        while app.operation.running {
            assert!(Instant::now() < end, "{}", app.operation.result);
            thread::sleep(Duration::from_millis(5));
            app.draw(canvas);
        }
        app.draw(canvas);
    }

    fn capture(canvas: &mut Canvas, name: &str) {
        if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
            let image = crate::snapshot_png::encode(1200, 750, canvas.data(), &[]);
            fs::write(PathBuf::from(dir).join(name), image).unwrap();
        }
    }

    fn caption_fits(app: &App, action: &str, label: &str) {
        let hit = app.hits.iter().find(|hit| hit.action == action).unwrap();
        assert!(
            crate::ui_font::measure_width(label, 13, true) <= hit.w - 8,
            "{label}"
        );
    }

    #[test]
    fn library_versions_selection_quality_and_rescan() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("versions-browser");
        let root = data.path.join("Recordings");
        let paths = fixtures::audio(&root);
        fs::write(data.path.join("studio.json"),r#"{"overrides":{"media_version_grouping":"{\"workers\":1,\"samples\":7,\"recursive\":false}"}}"#).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.cfg.dest = root.display().to_string();
        app.edit = app.cfg.clone();
        app.action("lib:open").unwrap();
        assert!(app.lib.waiting.is_some());
        assert!(!app.locked("lib:versions"));
        app.action("lib:library").unwrap();
        app.draw(&mut canvas);
        caption_fits(&app, "lib:versions", "Media versions");
        capture(&mut canvas, "version-library.png");
        app.action("lib:versions").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(app.operation.kind, crate::media_version_grouping::NAME);
        assert!(app
            .settings_category_keys(4)
            .iter()
            .any(|s| s.key == app.operation.kind));
        assert_eq!(app.operation.field("root"), root.to_str().unwrap());
        for action in crate::media_version_grouping::ACTIONS {
            assert!(
                app.hits
                    .iter()
                    .any(|hit| hit.action == format!("op:action:{action}")),
                "{action}"
            );
        }
        app.action("op:versions:options").unwrap();
        app.draw(&mut canvas);
        for key in [
            "root",
            "workers",
            "samples",
            "similarity_percent",
            "tagged_percent",
            "tolerance_ms",
        ] {
            assert!(
                app.hits
                    .iter()
                    .any(|hit| hit.action == format!("op:field:{key}")),
                "{key}"
            );
        }
        assert!(!app.operation.effective_bool("recursive"));
        app.action("op:toggle:recursive").unwrap();
        app.action("op:field:workers").unwrap();
        app.input("2");
        app.draw(&mut canvas);
        capture(&mut canvas, "version-settings.png");
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        let report = app
            .operation
            .last_response
            .as_ref()
            .unwrap_or_else(|| panic!("{}", app.operation.result));
        assert_eq!(report["workers_used"], 2);
        assert_eq!(report["settings"]["samples"], 7);
        assert_eq!(report["settings"]["recursive"], true);
        assert!(app.operation.result.ends_with("1 group"));
        assert!(version_quality(&report["groups"][0]["members"][0]).contains("24-bit"));
        caption_fits(&app, "op:versions:options", "Scan settings");
        caption_fits(&app, "op:versions:only", "Groups only");
        assert_eq!(
            report["groups"][0]["preferred"],
            serde_json::json!(paths[1])
        );
        assert!(app
            .hits
            .iter()
            .any(|hit| hit.action == "op:versions:expand:0"));
        assert!(!app
            .hits
            .iter()
            .any(|hit| hit.action == "op:versions:select:1"));
        app.action("op:versions:expand:0").unwrap();
        app.action("op:versions:select:1").unwrap();
        app.action("op:action:prefer").unwrap();
        app.draw(&mut canvas);
        capture(&mut canvas, "version-browser.png");
        caption_fits(&app, "op:versions:select:1", "Selected");
        assert!(app
            .hits
            .iter()
            .any(|hit| hit.action == "op:versions:select:1"));
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(
            app.operation.last_response.as_ref().unwrap()["groups"][0]["preferred"],
            serde_json::json!(paths[0])
        );
        app.action("op:versions:detail:1").unwrap();
        app.draw(&mut canvas);
        capture(&mut canvas, "version-details.png");
        caption_fits(&app, "op:versions:back", "Back to files");
        app.action("op:versions:back").unwrap();
        app.action("op:versions:select:0").unwrap();
        app.action("op:action:ungroup").unwrap();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(
            app.operation.last_response.as_ref().unwrap()["group_count"],
            0
        );
        app.action("op:versions:select:0").unwrap();
        app.action("op:versions:select:1").unwrap();
        app.action("op:action:group").unwrap();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(
            app.operation.last_response.as_ref().unwrap()["groups"][0]["origin"],
            "manual"
        );
        app.action("op:versions:expand:0").unwrap();
        app.action("op:versions:select:0").unwrap();
        app.action("op:action:prefer").unwrap();
        app.operation
            .fields
            .insert("root".into(), root.join("missing").display().to_string());
        app.draw(&mut canvas);
        assert!(app.operation.last_response.is_none());
        assert!(app.operation.versions.selected.is_empty());
        assert!(app.operation.versions.expanded.is_empty());
        assert_eq!(app.operation.action, "scan");
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert!(
            app.operation.result.starts_with("Error"),
            "{}",
            app.operation.result
        );
        app.operation
            .fields
            .insert("root".into(), root.display().to_string());
        app.action("op:action:list").unwrap();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert_eq!(
            app.operation.last_response.as_ref().unwrap()["groups"][0]["origin"],
            "manual"
        );
        app.action("op:versions:select:0").unwrap();
        app.action("op:action:restore").unwrap();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        for i in 0..6 {
            fs::copy(&paths[0], root.join(format!("Recording {i}.wav"))).unwrap();
        }
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        app.action("op:versions:only").unwrap();
        app.action("op:versions:expand:0").unwrap();
        app.action("op:versions:select:0").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:jobs:1"));
        app.action("op:jobs:1").unwrap();
        app.draw(&mut canvas);
        let next = app
            .hits
            .iter()
            .find(|hit| hit.action.starts_with("op:versions:select:"))
            .unwrap()
            .action
            .clone();
        assert_ne!(next, "op:versions:select:0");
        app.action(&next).unwrap();
        assert_eq!(app.operation.versions.selected.len(), 2);
        app.action("op:action:group").unwrap();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        let groups = app.operation.last_response.as_ref().unwrap()["groups"]
            .as_array()
            .unwrap();
        assert!(groups
            .iter()
            .any(|group| group["origin"] == "manual"
                && group["members"].as_array().unwrap().len() == 2));
    }
}
