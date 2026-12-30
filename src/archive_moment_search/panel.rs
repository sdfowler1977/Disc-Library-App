// Operations panel for a local selection, grouped by match and by sequence step.
const MOMENT_WAVEFORM_TITLE: &str = "Waveform";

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
        "vocabulary" => "Examples (images and WAV)",
        "visual_confidence" => "Scene similarity (0–1)",
        "scene_threshold" => "Scene change (0–1)",
        "ocr_confidence" => "Character confidence (0–1)",
        "ocr_language" => "Text language (3 letters)",
        "speech_confidence" => "Spoken similarity (0–1)",
        "language_confidence" => "Language confidence (0–1)",
        "semantic_threshold" => "Semantic match (0–1)",
        "phonetic_confidence" => "Phonetic match (0–1)",
        "ai_assist" => "AI semantic assist",
        "reference_image" => "Reference image",
        "reference_video" => "Reference video clip",
        "reference_audio" => "Reference audio clip",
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
        "reference_image" | "reference_video" | "reference_audio"
            if value.as_str().unwrap_or("").is_empty() =>
        {
            "Optional".into()
        }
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
    let count = |n: &OperationValue, one: &str, many: &str| {
        format!("{n} {}", if n == 1 { one } else { many })
    };
    let counts = &v["counts"];
    let summary = format!(
        "{}  ·  {}  ·  {}  ·  {}",
        count(&v["sources"], "file", "files"),
        count(&counts["visual"], "scene", "scenes"),
        count(&counts["ocr"], "text line", "text lines"),
        count(&counts["speech"], "speech span", "speech spans")
    );
    if v["action"] == "search" {
        format!("{}  ·  {summary}", count(&v["total"], "match", "matches"))
    } else {
        format!("{summary}  ·  {} reused", v["reused"])
    }
}

fn moment_tail(value: &str, width: i32) -> String {
    use disc_library::ui_font::measure_width;
    let mut space = width - 14;
    if measure_width(value, 14, true) <= space {
        return value.into();
    }
    space -= measure_width("…", 14, true);
    let mut start = value.len();
    for (i, ch) in value.char_indices().rev() {
        space -= measure_width(ch.encode_utf8(&mut [0; 4]), 14, true);
        if space < 0 {
            break;
        }
        start = i;
    }
    format!("…{}", &value[start..])
}

impl App {
    fn moment_waveform(&self, path: &std::path::Path) -> Option<crate::preview_viewport::Picture> {
        use crate::preview_viewport::{Picture, Size};
        if self.operation.kind != "archive_moment_search"
            || !self.operation.previewing
            || !crate::archive_moment_search::audio_only(path)
        {
            return None;
        }
        let report = self.operation.last_response.as_ref()?;
        let item = if report["action"] == "jump" {
            report
        } else {
            report["results"]
                .as_array()?
                .iter()
                .find(|item| item["source"].as_str() == path.to_str())?
        };
        let area = self.preview_view.viewport.area;
        Some(Picture {
            size: Size::new(area.w.max(1) as u32, area.h.max(1) as u32),
            duration_ms: item["duration_ms"].as_u64()?,
            ..Picture::empty()
        })
    }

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
                let dir = path
                    .parent()
                    .and_then(|s| s.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or_default();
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
            width - if pages > 1 { 375 } else { 168 },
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

/// Present an audio-only selection on the same seekable transport as video.
/// The envelope is measured over the complete original PCM timeline. The
/// cursor and level meter start at the selected sample, even between ticks.
fn moment_audio_frames(
    path: &std::path::Path,
    start: u64,
    picture: crate::preview_viewport::Picture,
    stats: &media::PreviewAudio,
    mut emit: impl FnMut(Vec<u32>, (u32, u32), i64) -> bool,
) -> R<()> {
    use std::sync::atomic::Ordering::Relaxed;
    let track = crate::archive_moment_search::audio_track(path, start)?;
    let size = (picture.size.width, picture.size.height);
    let (w, h) = (size.0 as usize, size.1 as usize);
    let n = track.frames();
    let rate = u128::from(track.sample_rate);
    let duration = (n as u128 * 1000).div_ceil(rate) as u64;
    let sample = |ms| ((ms as u128 * rate / 1000).min(n as u128)) as usize;
    let peak = |from: usize, to: usize| {
        track.samples[from * track.channels..to * track.channels]
            .iter()
            .fold(0f32, |p, x| p.max(x.abs()))
            .min(1.)
    };
    let mut pixels = vec![0x1e1815; w * h];
    let row = h / 2;
    for x in 0..w {
        let first = x * n / w;
        let end = ((x + 1) * n / w).max(first + 1);
        let radius = (peak(first, end) * row as f32) as usize;
        for y in row.saturating_sub(radius)..=(row + radius).min(h - 1) {
            pixels[y * w + x] = 0xccb555;
        }
    }
    let mut tick = 0;
    let mut at = start;
    while at < duration {
        tick += 1;
        let next = start.saturating_add(picture.cadence.time_at(tick));
        let (first, end) = (sample(at), sample(next));
        let level = (peak(first, end) * 32768.) as u32;
        stats.peak.fetch_max(level, Relaxed);
        stats.recent_peak.store(level, Relaxed);
        stats
            .samples
            .fetch_add(((end - first) * track.channels) as u64, Relaxed);
        let mut frame = pixels.clone();
        let x = first * w / n;
        for line in frame.chunks_exact_mut(w) {
            line[x] = 0xffffff;
        }
        if !emit(frame, size, at as i64) {
            break;
        }
        at = next;
    }
    stats.done.store(true, Relaxed);
    Ok(())
}

#[cfg(test)]
mod archive_moment_search_gui {
    use super::*;

    fn wait(app: &mut App, canvas: &mut Canvas) {
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.operation.running {
            assert!(Instant::now() < deadline, "{}", app.operation.result);
            thread::sleep(Duration::from_millis(5));
            app.draw(canvas);
        }
        app.draw(canvas);
    }

    fn snapshot(canvas: &mut Canvas, name: &str) {
        if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
            let png = crate::snapshot_png::encode(1440, 900, canvas.data(), &[]);
            fs::write(PathBuf::from(dir).join(name), png).unwrap();
        }
    }

    #[test]
    fn audio_jump_positions_the_waveform_and_meter_at_the_requested_sample() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("moment-audio");
        crate::moment_media::cpu_settings(&data.path);
        let path = data.path.join("Interview.mp3");
        fs::write(
            &path,
            include_bytes!("../../tests/fixtures/spoken_language/english_speech.mp3"),
        )
        .unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        app.action("operations_page").unwrap();
        app.action("op:kind:archive_moment_search").unwrap();
        app.action("op:action:jump").unwrap();
        app.operation.source = path.to_string_lossy().into_owned();
        app.action("op:field:timestamp_ms").unwrap();
        app.operation.input("1375");
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert!(app.page == Page::Preview, "{}", app.operation.result);
        assert!(app.operation.moment_audio);
        assert!(disc_library::ui_font::measure_width(MOMENT_WAVEFORM_TITLE, 23, true) <= 222);
        assert!(app.preview_view.transport.duration_ms > 1375);
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.ms == 0 {
            assert!(
                Instant::now() < deadline && app.stream.is_some(),
                "{}",
                app.prev_error
            );
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(app.ms, 1375);
        assert!(
            app.preview_audio
                .samples
                .load(std::sync::atomic::Ordering::Relaxed)
                > 0
        );
        app.draw(&mut canvas);
        snapshot(&mut canvas, "moment-waveform.png");
    }

    #[test]
    fn search_controls_cancellation_failure_and_direct_step_playback() {
        let _guard = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("moment-panel");
        crate::moment_media::cpu_settings(&data.path);
        let source = data.path.join("Station.mov");
        crate::moment_media::movie(&source);
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        app.action("operations_page").unwrap();
        app.action("op:kind:archive_moment_search").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.action, "search");
        let mut shown = std::collections::BTreeSet::new();
        for action in ["jump", "index", "reindex", "search"] {
            app.action(&format!("op:action:{action}")).unwrap();
            let mut page = 0;
            loop {
                app.draw(&mut canvas);
                assert!(app.hits.iter().any(|hit| hit.action == "op:execute"));
                for hit in &app.hits {
                    if hit.action.starts_with("op:field:")
                        || hit.action.starts_with("op:toggle:")
                        || hit.action.starts_with("op:choice:")
                    {
                        shown.insert(hit.action.split(':').nth(2).unwrap().to_owned());
                    }
                }
                page += 1;
                let next = format!("op:fields:{page}");
                if !app.hits.iter().any(|hit| hit.action == next) {
                    break;
                }
                app.action(&next).unwrap();
            }
            app.action("op:fields:0").unwrap();
        }
        for field in widget_list("archive_moment_search", "fields") {
            assert!(
                shown.contains(field.split(':').next().unwrap()),
                "{field} in {shown:?}"
            );
        }
        app.action("op:field:query").unwrap();
        app.operation
            .input("visual:red then ocr:exit then speech:aboard");
        app.action("op:field:source").unwrap();
        app.operation.input(source.to_str().unwrap());
        app.draw(&mut canvas);
        snapshot(&mut canvas, "moment-search.png");
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        snapshot(&mut canvas, "moment-results.png");
        let response = app
            .operation
            .last_response
            .as_ref()
            .expect(&app.operation.result);
        assert_eq!(response["total"], 1, "{response}");
        assert!(app.operation.result.starts_with("1 match  ·  1 file  ·"));
        assert!(disc_library::ui_font::measure_width(&app.operation.result, 15, true) < 900);
        assert!(moment_tail(&app.operation.source, 240).ends_with("Station.mov"));
        assert!(moment_tail(app.operation.field("query"), 240).ends_with("speech:aboard"));
        let index = PathBuf::from(response["index"].as_str().unwrap());
        let bytes = fs::read(&index).unwrap();
        assert!(app.hits.iter().any(|h| h.action == "op:moment:0:2"));
        app.action("op:moment:edit").unwrap();
        app.action("op:action:reindex").unwrap();
        app.action("op:execute").unwrap();
        app.action("op:moment:cancel").unwrap();
        wait(&mut app, &mut canvas);
        assert!(
            app.operation.result.contains("cancelled"),
            "{}",
            app.operation.result
        );
        assert_eq!(bytes, fs::read(&index).unwrap());
        app.operation.source = data.path.join("absent.mov").to_string_lossy().into_owned();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert!(
            app.operation.result.contains("absent.mov"),
            "{}",
            app.operation.result
        );
        assert_eq!(bytes, fs::read(&index).unwrap());
        app.operation.source.clear();
        app.action("op:action:search").unwrap();
        app.action("op:execute").unwrap();
        wait(&mut app, &mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "op:moment:0:1"),
            "{}",
            app.operation.result
        );
        app.action("op:moment:0:1").unwrap();
        assert!(app.page == Page::Preview);
        assert!(!app.operation.moment_audio);
        assert_eq!(app.operation.preview.as_ref(), Some(&source));
        let deadline = Instant::now() + Duration::from_secs(60);
        while app.ms == 0 {
            assert!(
                Instant::now() < deadline && app.stream.is_some(),
                "{}",
                app.prev_error
            );
            app.poll();
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(app.ms, 500);
        app.draw(&mut canvas);
        snapshot(&mut canvas, "moment-playback.png");
    }
}
