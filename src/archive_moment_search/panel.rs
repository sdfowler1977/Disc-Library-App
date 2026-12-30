// Operations panel for a local selection, grouped by match and by sequence step.
fn moment_label(key: &str) -> &str {
    match key {
        "query" => "Description or ordered events",
        "root" => "Library folder",
        "source" => "Single file",
        "directory" => "Index folder",
        "extensions" => "Included extensions",
        "visual" => "Visual scenes",
        "speech" => "Speech",
        "ocr" => "On-screen text",
        "captions" => "Timed transcripts",
        "recursive" => "Include subfolders",
        "vocabulary" => "Spoken examples (WAV folder)",
        "scene_threshold" => "Scene change (0–1)",
        "ocr_confidence" => "Character confidence (0–1)",
        "speech_confidence" => "Spoken similarity (0–1)",
        "language_confidence" => "Language confidence (0–1)",
        "interval_ms" => "Sampling interval (ms)",
        "pause_ms" => "Speech pause (ms)",
        "timestamp_ms" => "Position (ms)",
        "start_ms" => "From (ms)",
        "end_ms" => "Until (ms)",
        "max_gap_ms" => "Maximum gap (ms)",
        "workers" => "CPU workers",
        "order" => "Result order",
        "limit" => "Result limit",
        "offset" => "Skip matches",
        _ => key,
    }
}

fn moment_hint(key: &str, value: &OperationValue) -> String {
    match key {
        "query" => "red scene then ocr:EXIT".into(),
        "root" => "Catalog or current index".into(),
        "source" => "Choose one file".into(),
        "timestamp_ms" => "Enter milliseconds".into(),
        "extensions" if value.as_str().unwrap_or("").is_empty() => "Library preferences".into(),
        "directory" if value.as_str().unwrap_or("").is_empty() => "Catalog folder".into(),
        "vocabulary" if value.as_str().unwrap_or("").is_empty() => "Optional".into(),
        "interval_ms" if value == 0 => "Every frame".into(),
        "workers" if value == 0 => "Automatic".into(),
        "end_ms" if value == 0 => "End of clip".into(),
        "limit" | "max_gap_ms" if value == 0 => "Unlimited".into(),
        _ => value
            .as_str()
            .map(str::to_owned)
            .unwrap_or_else(|| value.to_string()),
    }
}

fn moment_summary(v: &OperationValue) -> String {
    if v["action"] == "jump" {
        return format!(
            "{}   ·   {}   ·   {}",
            watch_time(v["decoded_ms"].as_u64().unwrap_or_default()),
            v["source"].as_str().unwrap_or_default(),
            v["description"].as_str().unwrap_or_default()
        );
    }
    let counts = &v["counts"];
    let mut summary = format!(
        "{} files   ·   {} scenes   ·   {} text lines   ·   {} speech intervals   ·   {} reused",
        v["sources"], counts["visual"], counts["ocr"], counts["speech"], v["reused"]
    );
    if v["action"] == "search" {
        summary = format!("{} matches   ·   {summary}", v["total"]);
    }
    summary
}

impl App {
    fn moment_command(&mut self, command: &str) -> R<()> {
        if command == "cancel" {
            if let Some(stop) = &self.operation.moment_stop {
                stop.store(true, std::sync::atomic::Ordering::Release);
                self.operation.result = "Cancelling…".into();
            }
            return Ok(());
        }
        if self.operation.running {
            return Ok(());
        }
        if command == "edit" || command == "results" {
            self.operation.moment_results =
                command == "results" && self.operation.last_response.is_some();
            return Ok(());
        }
        let (row, step) = command.split_once(':').ok_or("Select a moment")?;
        let i = row.parse::<usize>().map_err(|_| "Invalid result")?;
        let j = step.parse::<usize>().map_err(|_| "Invalid step")?;
        let hit = self
            .operation
            .last_response
            .as_ref()
            .and_then(|v| v["results"].get(i))
            .ok_or("Refresh moment results")?;
        let path = PathBuf::from(hit["source"].as_str().ok_or("Missing result source")?);
        let at = hit["events"][j]["start_ms"]
            .as_u64()
            .ok_or("Missing result time")?;
        if !path.is_file() {
            self.operation.moment_results = false;
            return Err(format!("Missing media at {}", path.display()));
        }
        if crate::archive_moment_search::audio_only(&path) {
            self.operation.source = path.to_string_lossy().into_owned();
            self.operation
                .fields
                .insert("timestamp_ms".into(), at.to_string());
            self.operation.action = "jump";
            self.operation.field_page = 0;
            return self.operation_action_inner("op:execute");
        }
        self.operation.preview = Some(path);
        self.operation.previewing = true;
        self.preview_for(Some(at));
        Ok(())
    }

    fn draw_moments(&mut self, c: &mut Canvas, x: i32, width: i32, bottom: i32) {
        let Some(v) = self.operation.last_response.as_ref() else {
            self.operation.moment_results = false;
            return;
        };
        let Some(results) = v["results"].as_array() else {
            self.operation.moment_results = false;
            return;
        };
        let offset = v["offset"].as_u64().unwrap_or_default();
        let per_page = ((bottom - 285) / 72).max(1) as usize;
        let total = results
            .iter()
            .map(|hit| hit["events"].as_array().map_or(0, Vec::len))
            .sum::<usize>();
        let pages = total.div_ceil(per_page).max(1);
        let page = self.operation.job_page.min(pages - 1);
        let rows: Vec<_> = results
            .iter()
            .enumerate()
            .flat_map(|(i, hit)| {
                let steps = hit["events"].as_array().into_iter().flatten();
                steps.enumerate().map(move |(j, event)| (i, j, hit, event))
            })
            .skip(page * per_page)
            .take(per_page)
            .map(|(i, j, hit, event)| {
                let source = hit["source"].as_str().unwrap_or_default();
                let path = std::path::Path::new(source);
                let title = path.file_name().and_then(|s| s.to_str()).unwrap_or(source);
                let dir = path.parent().and_then(|s| s.to_str()).unwrap_or_default();
                let step = if hit["events"]
                    .as_array()
                    .is_some_and(|steps| steps.len() > 1)
                {
                    format!("   ·   Step {}", j + 1)
                } else {
                    String::new()
                };
                let start = watch_time(event["start_ms"].as_u64().unwrap_or_default());
                let end = watch_time(event["end_ms"].as_u64().unwrap_or_default());
                let channel = match event["channel"].as_str() {
                    Some("ocr") => "On-screen text",
                    Some("visual") => "Scene",
                    _ => "Speech",
                };
                let label = format!(
                    "{}{}   ·   {title}   ·   {channel}   ·   {}   ·   {dir}",
                    offset.saturating_add(i as u64 + 1),
                    step,
                    event["evidence"].as_str().unwrap_or_default()
                );
                let detail = format!(
                    "{start} – {end}     {}",
                    event["text"].as_str().unwrap_or_default()
                );
                (label, detail, format!("op:moment:{i}:{j}"), start)
            })
            .collect();
        self.btn(c, x, 216, 142, 36, "op:moment:edit", "Edit search", 0);
        c.txt(
            x + 158,
            224,
            width - 375,
            &self.operation.result,
            15,
            true,
            WHITE,
        );
        if pages > 1 {
            c.txt(
                x + width - 210,
                224,
                104,
                &format!("{} / {pages}", page + 1),
                14,
                false,
                SOFT,
            );
            let prev = format!("op:jobs:{}", page.saturating_sub(1));
            let next = format!("op:jobs:{}", page + 1);
            self.btn(
                c,
                x + width - 96,
                216,
                44,
                36,
                if page > 0 { &prev } else { "" },
                "‹",
                0,
            );
            self.btn(
                c,
                x + width - 44,
                216,
                44,
                36,
                if page + 1 < pages { &next } else { "" },
                "›",
                0,
            );
        }
        for (n, (label, detail, action, time)) in rows.iter().enumerate() {
            let y = 268 + n as i32 * 72;
            c.panel(x, y, width, 64, 6, FIELD, LINE);
            c.txt(x + 16, y + 9, width - 220, label, 15, true, WHITE);
            c.txt(x + 16, y + 34, width - 220, detail, 14, false, SOFT);
            self.btn(
                c,
                x + width - 190,
                y + 13,
                176,
                38,
                action,
                &format!("Jump   {time}"),
                1,
            );
        }
    }
}
