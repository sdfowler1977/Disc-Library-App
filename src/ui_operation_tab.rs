use serde_json::Value as OperationValue;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

const OPERATION_WIDGET: &str =
    include_str!("../design/widgets/widget.disc-library.operations.dzv3");
fn operation_widget() -> &'static OperationValue {
    static DECLARATION: OnceLock<OperationValue> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        serde_json::from_str(OPERATION_WIDGET).expect("Operations widget declaration")
    })
}
fn widget_list(kind: &str, key: &str) -> Vec<&'static str> {
    let mut items: Vec<_> = operation_widget()["controls"][kind][key]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
        .collect();
    if kind == "audio_track_splitter" && key == "fields" {
        let mut expanded = Vec::with_capacity(items.len() + AUDIO_TRACK_SPLITTER_TAG_FIELDS.len());
        for spec in items {
            if spec == "tags:object" {
                expanded.extend_from_slice(&AUDIO_TRACK_SPLITTER_TAG_FIELDS);
            } else {
                expanded.push(spec);
            }
        }
        items = expanded;
    }
    items
}
const AUDIO_TRACK_SPLITTER_TAG_FIELDS: [&str; 11] = [
    "title:text",
    "artist:text",
    "album_artist:text",
    "album:text",
    "track_number:uint",
    "track_total:uint",
    "disc_number:uint",
    "disc_total:uint",
    "year:uint",
    "genre:text",
    "comment:text",
];
const MENU_FIELDS: [&str; 5] = [
    "state:choice:selected|activated|plain", "button:uint", "millis:uint",
    "menu_title:uint", "menu_number:uint",
];
struct OperationFrame {
    width: usize,
    height: usize,
    channels: usize,
    pixels: Vec<u8>,
    _memory_lease: Option<crate::memory_budget::HostMemoryLease>,
}
struct OperationPreviewBundle {
    frame: OperationFrame,
    picture: crate::preview_viewport::Picture,
    before_xrgb: Option<disc_library::preview_media_io::LeasedU32>,
    after_xrgb: Option<disc_library::preview_media_io::LeasedU32>,
    rendered_xrgb: disc_library::preview_media_io::LeasedU32,
    source_path: Option<PathBuf>,
    request: OperationValue,
    base_frame_a: u64,
    base_frame_b: u64,
    frame_count_a: u64,
    frame_count_b: u64,
    initial_frame: u64,
    split_ratio: f64,
    meta_line: String,
}
struct MenuFrame {
    width: usize,
    height: usize,
    rgba: Vec<u8>,
    _preview_lease: Option<crate::color_scopes::BudgetLease>,
}
fn color_frame_for_canvas(frame: crate::color_scopes::Frame) -> Result<MenuFrame, String> {
    let count = frame.width.checked_mul(frame.height).ok_or("Preview geometry overflow")?;
    let bytes = count.checked_mul(4).ok_or("Preview byte count overflow")?;
    let lease = crate::color_scopes::reserve_budget(bytes as u64)?;
    let _conversion = crate::color_scopes::reserve_budget((count as u64).saturating_mul(11))?;
    let (red, green, blue) = frame.display_rgb();
    if red.len() != count || green.len() != count || blue.len() != count
        || frame.alpha.as_ref().is_some_and(|plane| plane.len() != count)
    {
        return Err("Preview plane geometry mismatch".into());
    }
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(bytes).map_err(|_| "Insufficient memory for preview")?;
    for i in 0..count {
        let alpha = frame.alpha.as_ref().map_or(255, |plane| ((u32::from(plane[i]) + 128) / 257) as u8);
        rgba.extend_from_slice(&[red[i], green[i], blue[i], alpha]);
    }
    Ok(MenuFrame { width: frame.width, height: frame.height, rgba, _preview_lease: Some(lease) })
}
fn draw_color_frame(c: &mut Canvas, frame: &MenuFrame, x: i32, y: i32, w: i32, h: i32) {
    if frame.width == 0 || frame.height == 0 || w <= 0 || h <= 0 { return; }
    let scale = (c.px(w) as f64 / frame.width as f64)
        .min(c.px(h) as f64 / frame.height as f64);
    let dw = (frame.width as f64 * scale).max(1.0) as usize;
    let dh = (frame.height as f64 * scale).max(1.0) as usize;
    let stride = c.w as usize;
    let left = c.px(x).max(0) as usize + (c.px(w).max(0) as usize).saturating_sub(dw) / 2;
    let top = c.px(y).max(0) as usize + (c.px(h).max(0) as usize).saturating_sub(dh) / 2;
    let pixels = c.data();
    for row in 0..dh {
        let sy = row * frame.height / dh;
        for col in 0..dw {
            let src = (sy * frame.width + col * frame.width / dw) * 4;
            if left + col >= stride { break; }
            let Some(rgba) = frame.rgba.get(src..src + 4) else { continue; };
            if let Some(pixel) = pixels.get_mut((top + row).saturating_mul(stride).saturating_add(left + col)) {
                let background = if (row / 12 + col / 12) % 2 == 0 { 84 } else { 126 };
                let alpha = u32::from(rgba[3]);
                let blend = |sample: u8| ((u32::from(sample) * alpha + background * (255 - alpha) + 127) / 255) as u8;
                *pixel = u32::from_be_bytes([0, blend(rgba[0]), blend(rgba[1]), blend(rgba[2])]);
            }
        }
    }
}
fn list_columns(kind: &str, key: &str) -> Vec<(&'static str, &'static str)> {
    widget_list(kind, "fields")
        .into_iter()
        .find_map(|spec| {
            let (field, columns) = spec.split_once(":list:")?;
            (field == key).then(|| {
                columns
                    .split('|')
                    .filter_map(|column| column.split_once('.'))
                    .collect()
            })
        })
        .unwrap_or_default()
}
pub(crate) fn format_duration_ms(ms: u64) -> String {
    let total_secs = ms / 1000;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    format!("{hours:02}:{mins:02}:{secs:02}")
}

fn wrap_display_line(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_chars {
        return vec![trimmed.to_owned()];
    }
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in trimmed.split_whitespace() {
        let word_len = word.chars().count();
        let cur_len = current.chars().count();
        if cur_len > 0 && cur_len + 1 + word_len > max_chars {
            lines.push(std::mem::take(&mut current));
        }
        if word_len > max_chars {
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            let chars: Vec<char> = word.chars().collect();
            for chunk in chars.chunks(max_chars) {
                lines.push(chunk.iter().collect());
            }
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(word);
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

fn push_wrapped(out: &mut Vec<String>, text: impl AsRef<str>) {
    out.extend(wrap_display_line(text.as_ref(), 108));
}

fn format_byte_count(bytes: u64) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;
    if bytes >= GIB {
        format!("{:.2} GiB ({bytes} bytes)", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.2} MiB ({bytes} bytes)", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB ({bytes} bytes)", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} bytes")
    }
}

fn format_replay_save_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let format = response["format"]
        .as_str()
        .unwrap_or("mp4")
        .to_ascii_uppercase();
    let mut header = format!("Replay clip: saved ({format})");
    if let Some(mode) = response["mode"].as_str().filter(|s| !s.is_empty()) {
        header.push_str(&format!("  ·  {mode}"));
    }
    push_wrapped(&mut lines, header);
    if let Some(saved) = response["saved"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Saved: {saved}"));
    }
    let requested = response["requested_duration_seconds"].as_u64();
    let duration_ms = response["duration_ms"].as_u64();
    let grown = response["retention_grown"].as_bool();
    let mut window_parts = Vec::new();
    if let Some(req) = requested {
        window_parts.push(format!("requested {req} s"));
    }
    if let Some(ms) = duration_ms {
        window_parts.push(format!("actual {:.3} s ({ms} ms)", ms as f64 / 1000.0));
    }
    if let Some(g) = grown {
        window_parts.push(format!("retention grown: {}", if g { "yes" } else { "no" }));
    }
    if !window_parts.is_empty() {
        push_wrapped(&mut lines, format!("Window: {}", window_parts.join("  ·  ")));
    }
    let mut media_parts = Vec::new();
    if let (Some(w), Some(h)) = (
        response["canvas_width"].as_u64(),
        response["canvas_height"].as_u64(),
    ) {
        media_parts.push(format!("Canvas: {w}x{h}"));
    }
    if let Some(packets) = response["packet_count"].as_u64() {
        let video = response["video_packet_count"].as_u64().unwrap_or(0);
        let audio = response["audio_packet_count"].as_u64().unwrap_or(0);
        media_parts.push(format!("Packets: {packets} ({video} video, {audio} audio)"));
    }
    if let Some(bytes) = response["byte_count"].as_u64() {
        media_parts.push(format!("Size: {}", format_byte_count(bytes)));
    }
    if !media_parts.is_empty() {
        push_wrapped(&mut lines, media_parts.join("  ·  "));
    }
    if let Some(enc) = response["audio_encoding"].as_str().filter(|s| !s.is_empty()) {
        let mut audio_parts = vec![enc.to_ascii_uppercase()];
        if let Some(rate) = response["audio_sample_rate"].as_u64() {
            audio_parts.push(format!("{rate} Hz"));
        }
        if let Some(ch) = response["audio_channels"].as_u64() {
            audio_parts.push(format!("{ch} ch"));
        }
        push_wrapped(&mut lines, format!("Audio: {}", audio_parts.join("  ·  ")));
    }
    if let Some(keyframe) = response["starts_at_keyframe"].as_bool() {
        let trimmed = response["front_trimmed"].as_bool().unwrap_or(false);
        let extended = response["extended_by_ms"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!(
                "Alignment: keyframe start {}  ·  front trimmed {}  ·  extended {extended} ms",
                if keyframe { "yes" } else { "no" },
                if trimmed { "yes" } else { "no" }
            ),
        );
    }
    lines
}

fn format_crash_safe_recover_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let files = response["files"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let recovered = response["recovered"].as_u64().unwrap_or(0);
    if files.is_empty() {
        push_wrapped(&mut lines, "Recovery: no hybrid recordings found at target path");
    } else {
        push_wrapped(
            &mut lines,
            format!(
                "Recovery: {recovered} of {} recording(s) recovered",
                files.len()
            ),
        );
    }
    if let Some(path) = response["path"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Target: {path}"));
    }
    for file in files {
        let file_path = file["path"].as_str().unwrap_or("(recording)");
        let did_recover = file["recovered"].as_bool().unwrap_or(false);
        let fragments = file["fragments"].as_u64().unwrap_or(0);
        let file_bytes = file["file_bytes"].as_u64().unwrap_or(0);
        let dropped_bytes = file["dropped_bytes"].as_u64().unwrap_or(0);
        push_wrapped(&mut lines, format!("File: {file_path}"));
        push_wrapped(
            &mut lines,
            format!(
                "State: {}  ·  Fragments: {fragments}  ·  Size: {}  ·  Dropped: {}",
                if did_recover {
                    "Recovered"
                } else {
                    "Already clean"
                },
                format_byte_count(file_bytes),
                format_byte_count(dropped_bytes),
            ),
        );
        if let Some(tracks) = file["tracks"].as_array() {
            for (idx, track) in tracks.iter().enumerate() {
                let samples = track["samples"].as_u64().unwrap_or(0);
                let keyframes = track["keyframes"].as_u64().unwrap_or(0);
                let dur_ms = track["duration_ms"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!(
                        "Track {}: {samples} sample(s)  ·  {keyframes} keyframe(s)  ·  Duration: {} ({dur_ms} ms)",
                        idx + 1,
                        format_duration_ms(dur_ms),
                    ),
                );
            }
        }
    }
    lines
}

fn format_radio_recorder_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("status");
    match action {
        "status" => {
            let stations = response["stations_count"].as_u64().unwrap_or(0);
            let schedules = response["schedules_count"].as_u64().unwrap_or(0);
            let active = response["active_schedules"].as_u64().unwrap_or(0);
            let due = response["due_schedules"].as_u64().unwrap_or(0);
            let wishlist = response["wishlist_count"].as_u64().unwrap_or(0);
            let history = response["history_count"].as_u64().unwrap_or(0);
            let fmt = response["output_format"].as_str().unwrap_or("source");
            let dir = response["default_output_dir"].as_str().unwrap_or("");
            let mode = response["resource_mode"].as_str().unwrap_or("standard");
            let sched_active = response["scheduler"]["active"].as_bool().unwrap_or(false);
            let sched_label = if sched_active {
                let ms = response["scheduler"]["poll_interval_ms"].as_u64().unwrap_or(0);
                format!("active ({}s)", (ms / 1000).max(1))
            } else {
                "manual/standby".to_owned()
            };
            push_wrapped(
                &mut lines,
                format!("Radio recorder  ·  Stations: {stations}  ·  Schedules: {schedules} ({active} active, {due} due)"),
            );
            push_wrapped(
                &mut lines,
                format!("Wishlist: {wishlist}  ·  History: {history}  ·  Format: {fmt}  ·  Mode: {mode}  ·  Auto: {sched_label}"),
            );
            if !dir.is_empty() {
                push_wrapped(&mut lines, format!("Output folder: {dir}"));
            }
        }
        "stations_list" => {
            let count = response["count"].as_u64().unwrap_or(0);
            push_wrapped(&mut lines, format!("Saved stations: {count}"));
            if let Some(arr) = response["stations"].as_array() {
                for st in arr.iter().take(12) {
                    let id = st["id"].as_str().unwrap_or("");
                    let name = st["name"].as_str().unwrap_or("");
                    let genre = st["genre"].as_str().unwrap_or("");
                    let url = st["url"].as_str().unwrap_or("");
                    push_wrapped(&mut lines, format!("{name} [{id}] ({genre}) — {url}"));
                }
            }
        }
        "station_add" => {
            let st = &response["station"];
            let name = st["name"].as_str().unwrap_or("Station");
            let id = st["id"].as_str().unwrap_or("");
            let genre = st["genre"].as_str().unwrap_or("");
            let url = st["url"].as_str().unwrap_or("");
            let total = response["stations_count"].as_u64().unwrap_or(0);
            let genre_tag = if genre.is_empty() { String::new() } else { format!(" ({genre})") };
            push_wrapped(
                &mut lines,
                format!("Saved station: {name} [{id}]{genre_tag}  ·  Total stations: {total}"),
            );
            if !url.is_empty() {
                push_wrapped(&mut lines, format!("Stream URL: {url}"));
            }
        }
        "station_remove" => {
            let id = response["removed_id"].as_str().unwrap_or("");
            let total = response["stations_count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Removed station [{id}]  ·  Remaining stations: {total}"),
            );
        }
        "record_station" => {
            let name = response["station_name"].as_str().unwrap_or("Radio");
            let tracks = response["tracks_written"].as_u64().unwrap_or(0);
            let bytes = response["total_audio_bytes"].as_u64().unwrap_or(0);
            let wl = response["wishlist_matches"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!(
                    "Recorded {name}  ·  Tracks: {tracks}  ·  Audio: {}  ·  Wishlist hits: {wl}",
                    format_byte_count(bytes)
                ),
            );
            if let Some(arr) = response["tracks"].as_array() {
                for t in arr.iter().take(8) {
                    let title = t["title"].as_str().unwrap_or("Track");
                    let path = t["path"].as_str().unwrap_or("");
                    push_wrapped(&mut lines, format!("Track: {title} -> {path}"));
                }
            }
        }
        "record_multi" => {
            let req = response["requested"].as_u64().unwrap_or(0);
            let ok = response["succeeded"].as_u64().unwrap_or(0);
            let fail = response["failed"].as_u64().unwrap_or(0);
            let par = response["parallel_limit"].as_u64().unwrap_or(1);
            push_wrapped(
                &mut lines,
                format!("Multi-station capture: {ok}/{req} succeeded ({fail} failed, parallel limit {par})"),
            );
        }
        "wishlist_list" => {
            let count = response["count"].as_u64().unwrap_or(0);
            push_wrapped(&mut lines, format!("Radio wishlist items: {count}"));
            if let Some(arr) = response["items"].as_array() {
                for item in arr.iter().take(12) {
                    let id = item["id"].as_str().unwrap_or("");
                    let query = item["query"].as_str().unwrap_or("");
                    let hits = item["match_count"].as_u64().unwrap_or(0);
                    push_wrapped(&mut lines, format!("{query} [{id}] — {hits} match(es)"));
                }
            }
        }
        "wishlist_add" => {
            let item = &response["item"];
            let id = item["id"].as_str().unwrap_or("");
            let query = item["query"].as_str().unwrap_or("");
            let total = response["count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Added wishlist rule: {query} [{id}]  ·  Total rules: {total}"),
            );
        }
        "wishlist_remove" => {
            let id = response["removed_id"].as_str().unwrap_or("");
            let total = response["count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Removed wishlist rule [{id}]  ·  Remaining: {total}"),
            );
        }
        "schedule_list" => {
            let count = response["count"].as_u64().unwrap_or(0);
            push_wrapped(&mut lines, format!("Scheduled radio recordings: {count}"));
            if let Some(arr) = response["schedules"].as_array() {
                for sc in arr.iter().take(12) {
                    let name = sc["name"].as_str().unwrap_or("");
                    let rec = sc["recurrence"].as_str().unwrap_or("once");
                    let next = sc["next_run_utc"].as_str().unwrap_or("");
                    let dur = sc["duration_seconds"].as_u64().unwrap_or(0);
                    let on = if sc["enabled"].as_bool().unwrap_or(false) { "on" } else { "off" };
                    push_wrapped(&mut lines, format!("{name} ({rec}, {dur}s, {on}) — next {next}"));
                }
            }
        }
        "schedule_add" => {
            let sc = &response["schedule"];
            let name = sc["name"].as_str().unwrap_or("Schedule");
            let id = sc["id"].as_str().unwrap_or("");
            let rec = sc["recurrence"].as_str().unwrap_or("once");
            let next = sc["next_run_utc"].as_str().unwrap_or("");
            let dur = sc["duration_seconds"].as_u64().unwrap_or(0);
            let total = response["count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Saved radio schedule: {name} [{id}] ({rec}, {dur}s)  ·  Total: {total}"),
            );
            if !next.is_empty() {
                push_wrapped(&mut lines, format!("Next run (UTC): {next}"));
            }
        }
        "schedule_remove" => {
            let id = response["removed_id"].as_str().unwrap_or("");
            let total = response["count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Removed radio schedule [{id}]  ·  Remaining: {total}"),
            );
        }
        "schedule_run_due" => {
            let ran = response["executed_count"].as_u64().unwrap_or(0);
            let ok = response["succeeded"].as_u64().unwrap_or(0);
            let fail = response["failed"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Due schedules executed: {ran}  ·  Succeeded: {ok}  ·  Failed: {fail}"),
            );
        }
        "history" => {
            let count = response["count"].as_u64().unwrap_or(0);
            push_wrapped(&mut lines, format!("Recorded track history: {count}"));
            if let Some(arr) = response["entries"].as_array() {
                for e in arr.iter().take(10) {
                    let st = e["station_name"].as_str().unwrap_or("");
                    let title = e["title"].as_str().unwrap_or("");
                    let ts = e["recorded_utc"].as_str().unwrap_or("");
                    push_wrapped(&mut lines, format!("{ts}  ·  {st}: {title}"));
                }
            }
        }
        other => {
            push_wrapped(&mut lines, format!("Radio recorder action completed: {other}"));
        }
    }
    lines
}

fn format_podcast_manager_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("status");
    match action {
        "status" => {
            let subs = response["subscriptions_count"].as_u64().unwrap_or(0);
            let eps = response["total_episodes"].as_u64().unwrap_or(0);
            let dl = response["downloaded_episodes"].as_u64().unwrap_or(0);
            let due = response["due_refreshes"].as_u64().unwrap_or(0);
            let poll = response["poll_interval_minutes"].as_u64().unwrap_or(60);
            let fmt = response["output_format"].as_str().unwrap_or("source");
            let sched_active = response["scheduler"]["active"].as_bool().unwrap_or(false);
            let sched_label = if sched_active {
                let ms = response["scheduler"]["poll_interval_ms"].as_u64().unwrap_or(0);
                format!("active ({}s)", (ms / 1000).max(1))
            } else {
                "manual/standby".to_owned()
            };
            push_wrapped(
                &mut lines,
                format!("Podcast manager  ·  Subscriptions: {subs}  ·  Episodes: {eps} ({dl} downloaded)  ·  Due polls: {due}"),
            );
            push_wrapped(
                &mut lines,
                format!("Default poll: {poll} min  ·  Format: {fmt}  ·  Auto: {sched_label}"),
            );
        }
        "list_subscriptions" => {
            let count = response["count"].as_u64().unwrap_or(0);
            push_wrapped(&mut lines, format!("Podcast subscriptions: {count}"));
            if let Some(arr) = response["subscriptions"].as_array() {
                for s in arr.iter().take(12) {
                    let id = s["id"].as_str().unwrap_or("");
                    let title = s["title"].as_str().unwrap_or("");
                    let eps = s["episodes_count"].as_u64().unwrap_or(0);
                    let dl = s["downloaded_count"].as_u64().unwrap_or(0);
                    push_wrapped(&mut lines, format!("{title} [{id}] — {eps} episodes ({dl} saved)"));
                }
            }
        }
        "subscribe" => {
            let id = response["subscription_id"].as_str().unwrap_or("");
            let title = response["title"].as_str().unwrap_or("");
            let eps = response["episodes_count"].as_u64().unwrap_or(0);
            push_wrapped(&mut lines, format!("Subscribed: {title} [{id}]  ·  Episodes: {eps}"));
        }
        "unsubscribe" => {
            let id = response["removed_id"].as_str().unwrap_or("");
            let left = response["subscriptions_count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Unsubscribed [{id}] (downloaded files preserved)  ·  Remaining feeds: {left}"),
            );
        }
        "refresh" => {
            let count = response["refreshed_count"].as_u64().unwrap_or(0);
            let new_eps = response["new_episodes_total"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Refreshed {count} feed(s)  ·  New episodes found: {new_eps}"),
            );
        }
        "episodes" => {
            let title = response["title"].as_str().unwrap_or("Podcast");
            let count = response["count"].as_u64().unwrap_or(0);
            let total = response["total"].as_u64().unwrap_or(count);
            push_wrapped(&mut lines, format!("{title}  ·  Showing {count} of {total} episodes"));
            if let Some(arr) = response["episodes"].as_array() {
                for (i, ep) in arr.iter().take(10).enumerate() {
                    let etitle = ep["title"].as_str().unwrap_or("Episode");
                    let saved = if ep["local_path"].as_str().is_some_and(|p| !p.is_empty()) {
                        "saved"
                    } else {
                        "remote"
                    };
                    push_wrapped(&mut lines, format!("#{i} {etitle} ({saved})"));
                }
            }
        }
        "download_episode" => {
            let title = response["episode_title"].as_str().unwrap_or("");
            let path = response["path"].as_str().unwrap_or("");
            let bytes = response["bytes"].as_u64().unwrap_or(0);
            let fmt = response["format"].as_str().unwrap_or("");
            push_wrapped(
                &mut lines,
                format!("Downloaded: {title} ({fmt}, {}) -> {path}", format_byte_count(bytes)),
            );
        }
        "schedule_set" => {
            let title = response["title"].as_str().unwrap_or("Podcast");
            let poll = response["poll_interval_minutes"].as_u64().unwrap_or(60);
            let auto_dl = if response["auto_download"].as_bool().unwrap_or(false) { "on" } else { "off" };
            let next = response["next_refresh_utc"].as_str().unwrap_or("");
            push_wrapped(
                &mut lines,
                format!("Podcast schedule updated: {title}  ·  Poll: {poll} min  ·  Auto-download: {auto_dl}"),
            );
            if !next.is_empty() {
                push_wrapped(&mut lines, format!("Next poll (UTC): {next}"));
            }
        }
        "schedule_run_due" => {
            let ran = response["executed_count"].as_u64().unwrap_or(0);
            let dl = response["total_downloaded"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Due podcast polls run: {ran}  ·  Episodes downloaded: {dl}"),
            );
        }
        other => {
            push_wrapped(&mut lines, format!("Podcast manager action completed: {other}"));
        }
    }
    lines
}

fn format_recording_recovery_prompt_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let audio_summary = |value: u64| {
        if value == 1 {
            "  ·  1 audio track".to_owned()
        } else {
            format!("  ·  {value} audio tracks")
        }
    };
    match response["action"].as_str().unwrap_or("list") {
        "list" => {
            let recordings = response["recordings"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if let Some(warnings) = response["warnings"].as_array() {
                for warning in warnings.iter().filter_map(OperationValue::as_str) {
                    push_wrapped(&mut lines, format!("Warning: {warning}"));
                }
            }
            if recordings.is_empty() {
                push_wrapped(&mut lines, "No unfinished recordings found");
            } else {
                let noun = if recordings.len() == 1 { "recording" } else { "recordings" };
                push_wrapped(&mut lines, format!("{} unfinished {noun}", recordings.len()));
            }
            for recording in recordings {
                let path = recording["path"].as_str().unwrap_or("(recording)");
                let container = recording["container"].as_str().unwrap_or("?");
                let state = recording["state"].as_str().unwrap_or("?");
                let size = recording["size_bytes"].as_u64().unwrap_or(0);
                let duration = recording["duration_ms"].as_u64().unwrap_or(0);
                let audio = recording["audio_tracks"].as_u64().unwrap_or(0);
                let state_label = match state {
                    "partial" => "Partial",
                    "uncertain_completion" => "Completion uncertain",
                    other => other,
                };
                let journal_note = if recording["orphan"].as_bool().unwrap_or(false) {
                    "  ·  Found by folder scan"
                } else {
                    ""
                };
                push_wrapped(&mut lines, format!("File: {path}"));
                push_wrapped(
                    &mut lines,
                    format!(
                        "State: {state_label}  ·  Container: {container}  ·  Size: {}  ·  Duration: {} ({duration} ms){}{journal_note}",
                        format_byte_count(size),
                        format_duration_ms(duration),
                        audio_summary(audio),
                    ),
                );
                if let Some(tracks) = recording["tracks"].as_array() {
                    for (idx, track) in tracks.iter().enumerate() {
                        let kind = track["kind"].as_str().unwrap_or("?");
                        let codec = track["codec"].as_str().unwrap_or("?");
                        let language = track["language"].as_str().unwrap_or("");
                        let samples = track["samples"].as_u64().unwrap_or(0);
                        let language_note = if language.is_empty() {
                            String::new()
                        } else {
                            format!("  ·  language {language}")
                        };
                        push_wrapped(
                            &mut lines,
                            format!("Track {}: {kind} {codec}  ·  {samples} sample(s){language_note}", idx + 1),
                        );
                    }
                }
            }
        }
        "recover" => {
            let path = response["path"].as_str().unwrap_or("(recording)");
            let recovered = response["recovered"].as_bool().unwrap_or(false);
            let verified = response["verified"].as_bool().unwrap_or(false);
            let container = response["container"].as_str().unwrap_or("?");
            let state = response["state"].as_str().unwrap_or("?");
            let size = response["size_bytes"].as_u64().unwrap_or(0);
            let duration = response["duration_ms"].as_u64().unwrap_or(0);
            let audio = response["audio_tracks"].as_u64().unwrap_or(0);
            let dropped = response["dropped_bytes"].as_u64().unwrap_or(0);
            let dropped_note = if dropped > 0 {
                format!("  ·  Dropped: {}", format_byte_count(dropped))
            } else {
                String::new()
            };
            push_wrapped(&mut lines, format!("File: {path}"));
            push_wrapped(
                &mut lines,
                format!(
                    "Recovery: {}  ·  Verified: {verified}  ·  Container: {container}  ·  State: {state}  ·  Size: {}  ·  Duration: {} ({duration} ms){}{}",
                    if recovered {
                        "Recovered"
                    } else {
                        "File unchanged"
                    },
                    format_byte_count(size),
                    format_duration_ms(duration),
                    audio_summary(audio),
                    dropped_note,
                ),
            );
            if let Some(note) = response["container_note"].as_str() {
                push_wrapped(&mut lines, note);
            }
        }
        "keep_partial" => {
            let path = response["path"].as_str().unwrap_or("(recording)");
            let size = response["size_bytes"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("File: {path}  ·  Kept exactly as it is  ·  Size: {}", format_byte_count(size)),
            );
        }
        "discard" => {
            let path = response["path"].as_str().unwrap_or("(recording)");
            let review = response["review_path"].as_str().unwrap_or("(review area)");
            push_wrapped(&mut lines, format!("File: {path}"));
            push_wrapped(&mut lines, format!("Moved to the review area: {review}"));
        }
        "restore" => {
            let review = response["path"].as_str().unwrap_or("(review area)");
            let restored_to = response["restored_to"].as_str().unwrap_or("(original path)");
            push_wrapped(
                &mut lines,
                format!("Restored {review} back to {restored_to}"),
            );
        }
        _ => {}
    }
    lines
}

fn format_recording_pause_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    for line in crate::recording_pause::format_operation_lines(response) {
        push_wrapped(&mut lines, line);
    }
    lines
}

fn format_studio_status_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let mode = response
        .pointer("/workspace/mode")
        .or_else(|| response.pointer("/capture_settings/mode"))
        .and_then(OperationValue::as_str)
        .unwrap_or("standard");
    let capture_running = response
        .pointer("/capture/running")
        .and_then(OperationValue::as_bool)
        .unwrap_or(false);
    let capture_label = if capture_running {
        let name = response
            .pointer("/capture/name")
            .and_then(OperationValue::as_str)
            .unwrap_or("recording");
        let frames = response
            .pointer("/capture/frames")
            .and_then(OperationValue::as_u64)
            .unwrap_or(0);
        format!("Recording ({name}, {frames} frames)")
    } else {
        "Idle".to_owned()
    };
    let stream_running = response
        .pointer("/stream/running")
        .and_then(OperationValue::as_bool)
        .unwrap_or(false);
    push_wrapped(
        &mut lines,
        format!(
            "Studio: {mode} mode  ·  Capture: {capture_label}  ·  Stream: {}",
            if stream_running { "Live" } else { "Off" }
        ),
    );
    if let Some(replay) = response.get("replay").filter(|v| v.is_object()) {
        let rmode = replay["mode"].as_str().unwrap_or("Replay");
        let retention_ms = replay["retention_ms"].as_u64().unwrap_or(0);
        let retention_s = replay["retention_seconds"]
            .as_u64()
            .unwrap_or_else(|| retention_ms.div_ceil(1000));
        let budget = replay["budget_bytes"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!(
                "Replay buffer: {rmode}  ·  Window: {retention_s} s ({retention_ms} ms)  ·  Budget: {}",
                format_byte_count(budget)
            ),
        );
        let packets = replay["packet_count"].as_u64().unwrap_or(0);
        let resident = replay["resident_bytes"].as_u64().unwrap_or(0);
        let headroom = replay["headroom"].as_u64().unwrap_or(0);
        let mut occ = format!(
            "Replay occupancy: {packets} packet(s)  ·  Resident: {}  ·  Headroom: {}",
            format_byte_count(resident),
            format_byte_count(headroom),
        );
        if let Some(span) = replay["span_ms"].as_u64() {
            occ.push_str(&format!("  ·  Span: {:.3} s ({span} ms)", span as f64 / 1000.0));
        }
        push_wrapped(&mut lines, occ);
    }
    if let Some(scene) = response.get("scene").filter(|v| v.is_object()) {
        let active = scene["name"].as_str().unwrap_or("(none)");
        let count = scene["count"].as_u64().unwrap_or(0);
        let transition = scene["transition"].as_str().unwrap_or("cut");
        let codec = response
            .pointer("/encoder/codec")
            .and_then(OperationValue::as_str)
            .unwrap_or("h264");
        let pref = response
            .pointer("/encoder/preference")
            .and_then(OperationValue::as_str)
            .unwrap_or("auto");
        push_wrapped(
            &mut lines,
            format!(
                "Scene: {active} ({count} total)  ·  Transition: {transition}  ·  Encoder: {codec} ({pref})"
            ),
        );
    }
    if let Some(ws) = response.get("workspace").filter(|v| v.is_object()) {
        let container = ws["container"].as_str().unwrap_or("mp4");
        let timing = ws["nle_frame_timing"].as_str().unwrap_or("cfr");
        let color = ws["color_space"].as_str().unwrap_or("rec709");
        push_wrapped(
            &mut lines,
            format!("Workspace: container {container}  ·  timing {timing}  ·  color {color}"),
        );
    }
    lines
}

fn format_disc_identify_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    match response["kind"].as_str() {
        Some("disc") => {
            lines.push("Kind: Mounted disc".to_owned());
            if let Some(path) = response["path"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
            if let Some(display) = response.pointer("/title/display").and_then(OperationValue::as_str) {
                push_wrapped(&mut lines, format!("Title: {display}"));
            }
            if let Some(label) = response["volume_label"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Volume label: {label}"));
            }
            if let Some(identity) = response["identity"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Identity: {identity}"));
            }
            let total_titles = response["titles"].as_array().map_or(0, Vec::len);
            let chapters = response["chapters"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            let feature = response["feature_title"].as_u64();
            let duration = response["duration_ms"].as_u64().map(format_duration_ms);
            let mut summary = match feature {
                Some(num) => format!("Feature title: Title {num}  ·  {} chapter(s)", chapters.len()),
                None => format!("Chapters: {}", chapters.len()),
            };
            if let Some(dur) = duration {
                summary.push_str(&format!("  ·  {dur}"));
            }
            summary.push_str(&format!("  ·  {total_titles} title(s) on disc"));
            push_wrapped(&mut lines, summary);
            if let Some(tags) = response["tags"].as_array().filter(|t| !t.is_empty()) {
                let tag_text = tags
                    .iter()
                    .filter_map(|tag| {
                        Some(format!("{}={}", tag["key"].as_str()?, tag["value"].as_str()?))
                    })
                    .collect::<Vec<_>>()
                    .join("  ·  ");
                if !tag_text.is_empty() {
                    push_wrapped(&mut lines, format!("Tags: {tag_text}"));
                }
            }
            for chapter in chapters {
                let number = chapter["number"].as_u64().unwrap_or(0);
                let label = chapter["label"].as_str().unwrap_or("");
                let default_label = format!("Chapter {number:02}");
                let base = if label.is_empty() {
                    default_label
                } else if label == default_label {
                    label.to_owned()
                } else {
                    format!("{number:02}. {label}")
                };
                if let Some(start_ms) = chapter["start_ms"].as_u64() {
                    lines.push(format!("{base}  ·  {}", format_duration_ms(start_ms)));
                } else {
                    lines.push(base);
                }
            }
        }
        Some("image") => {
            lines.push("Kind: Disc image (ISO9660)".to_owned());
            if let Some(path) = response["path"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
            let label = response["volume_label"].as_str().unwrap_or("");
            push_wrapped(
                &mut lines,
                format!("Volume label: {}", if label.is_empty() { "(none)" } else { label }),
            );
            if let Some(fp) = response["fingerprint"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Fingerprint: {fp}"));
            }
            let prov: Vec<&str> = response["provenance"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(OperationValue::as_str)
                .collect();
            if prov.is_empty() {
                lines.push("Provenance fields: none".to_owned());
            } else {
                push_wrapped(&mut lines, format!("Provenance fields dropped: {}", prov.join(", ")));
            }
        }
        _ => {}
    }
    lines
}

fn format_drive_watch_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let state = if response["paused"].as_bool().unwrap_or(false) {
        "Paused"
    } else {
        "Active"
    };
    let polls = response["polls"].as_u64().unwrap_or(1);
    let interval = response["poll_interval_ms"].as_u64().unwrap_or(0);
    let elapsed = response["elapsed_ms"].as_u64().unwrap_or(0);
    let confirmations = response["confirmations"].as_u64().unwrap_or(0);
    let auto_eject = if response.pointer("/tray_policy/auto_eject").and_then(OperationValue::as_bool).unwrap_or(false) {
        "on"
    } else {
        "off"
    };
    let drives = response["drives"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let events = response["events"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let ledger = response["ledger"].as_u64().unwrap_or(0);
    let queue = response["queue"].as_u64().unwrap_or(0);
    let sequence = response["sequence"].as_u64().unwrap_or(0);

    push_wrapped(
        &mut lines,
        format!(
            "Watcher: {state}  ·  Polls: {polls}  ·  Interval: {interval} ms  ·  Elapsed: {elapsed} ms"
        ),
    );
    push_wrapped(
        &mut lines,
        format!(
            "Policy: confirmations {confirmations}  ·  Auto-eject: {auto_eject}  ·  Sequence: {sequence}"
        ),
    );
    push_wrapped(
        &mut lines,
        format!(
            "Summary: {} drive(s)  ·  {} event(s)  ·  {ledger} disc(s) in ledger  ·  {queue} ingest job(s)",
            drives.len(),
            events.len()
        ),
    );
    if let Some(cp) = response["checkpoint"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Checkpoint: {cp}"));
    }
    for drive in drives {
        let name = drive["drive"].as_str().unwrap_or("drive");
        let label = drive["label"].as_str().unwrap_or("");
        if label.is_empty() {
            push_wrapped(&mut lines, format!("Drive: {name}  ·  Empty tray"));
        } else {
            push_wrapped(&mut lines, format!("Drive: {name}  ·  {label}"));
        }
    }
    for line in response["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
    {
        push_wrapped(&mut lines, format!("Status: {line}"));
    }
    lines
}

fn format_bytes_compact(bytes: u64) -> String {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;
    const KIB: u64 = 1024;
    if bytes >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB as f64)
    } else if bytes >= MIB {
        format!("{:.1} MiB", bytes as f64 / MIB as f64)
    } else if bytes >= KIB {
        format!("{:.1} KiB", bytes as f64 / KIB as f64)
    } else {
        format!("{bytes} B")
    }
}

fn format_hw_encoder_tuning_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let platform = response["platform"].as_str().unwrap_or("Host encoder");
    let action = response["action"].as_str().unwrap_or("plan");
    let accepted = if response["accepted"].as_bool().unwrap_or(false) {
        "Accepted"
    } else {
        "Rejected"
    };
    let hw_pref = if response["hardware_preferred"].as_bool().unwrap_or(true) {
        "yes"
    } else {
        "no"
    };
    push_wrapped(
        &mut lines,
        format!("Platform: {platform}  ·  Action: {action}  ·  Status: {accepted}  ·  Hardware preferred: {hw_pref}"),
    );

    let width = response["picture"]["width"].as_u64().unwrap_or(0);
    let height = response["picture"]["height"].as_u64().unwrap_or(0);
    let fps = response["picture"]["frames_per_second"].as_u64().unwrap_or(0);
    let quality = response["quality_step"].as_str().unwrap_or("normal");
    let requested_codec = response["codec_request"].as_str().unwrap_or("HEVC");
    push_wrapped(
        &mut lines,
        format!("Picture: {width}x{height} @ {fps} fps  ·  Quality: {quality}  ·  Requested codec: {requested_codec}"),
    );

    let codec_obj = &response["codec"];
    let neg_codec = codec_obj["codec"].as_str().unwrap_or(requested_codec);
    let pix_fmt = codec_obj["pixel_format"].as_str().unwrap_or("NV12");
    let bit_depth = codec_obj["bit_depth"].as_u64().unwrap_or(8);
    let path_kind = if codec_obj["hardware"].as_bool().unwrap_or(false) {
        "hardware"
    } else {
        "software"
    };
    let rc_mode = codec_obj["rate_control"]
        .as_str()
        .or_else(|| response["rate"]["mode"].as_str())
        .unwrap_or("variable bitrate");
    let lookahead = codec_obj["lookahead_frames"].as_u64().unwrap_or(0);
    let mut codec_line = format!(
        "Negotiated codec: {neg_codec} ({pix_fmt}, {bit_depth}-bit, {path_kind})  ·  Rate control: {rc_mode}"
    );
    if lookahead > 0 {
        codec_line.push_str(&format!("  ·  Lookahead: {lookahead} frame(s)"));
    }
    push_wrapped(&mut lines, codec_line);

    let rate = &response["rate"];
    let target_kbps = rate["target_bitrate_kbps"].as_u64().unwrap_or(0);
    let max_kbps = rate["max_bitrate_kbps"].as_u64().unwrap_or(0);
    let buf_kb = rate["buffer_size_kbits"].as_u64().unwrap_or(0);
    let sw_kbps = response["software_bitrate_kbps"].as_u64().unwrap_or(0);
    let qmin = rate["min_quantizer"].as_u64().unwrap_or(0);
    let qmax = rate["max_quantizer"].as_u64().unwrap_or(51);
    push_wrapped(
        &mut lines,
        format!(
            "Bitrate: target {target_kbps} kbps  ·  max {max_kbps} kbps  ·  buffer {buf_kb} kb  ·  software {sw_kbps} kbps  ·  QP {qmin}-{qmax}"
        ),
    );

    let gop = &response["picture_group"];
    let kf = gop["keyframe_interval_frames"].as_u64().unwrap_or(0);
    let bf = gop["max_b_frames"].as_u64().unwrap_or(0);
    let refs = gop["reference_frames"].as_u64().unwrap_or(0);
    let scene_cut = if gop["scene_cut_keyframes"].as_bool().unwrap_or(false) {
        "on"
    } else {
        "off"
    };
    push_wrapped(
        &mut lines,
        format!(
            "Picture group: keyframe {kf} frames  ·  B-frames: {bf}  ·  References: {refs}  ·  Scene-cut keyframes: {scene_cut}"
        ),
    );

    if let Some(attempts) = response["attempts"].as_array().filter(|a| !a.is_empty()) {
        let summary = attempts
            .iter()
            .enumerate()
            .map(|(idx, attempt)| {
                let kind = if attempt["hardware"].as_bool().unwrap_or(false) {
                    "Hardware"
                } else {
                    "Software"
                };
                let kbps = attempt["bitrate_kbps"].as_u64().unwrap_or(0);
                format!("{}. {kind} @ {kbps} kbps", idx + 1)
            })
            .collect::<Vec<_>>()
            .join("  ·  ");
        push_wrapped(&mut lines, format!("Attempts: {summary}"));
    }

    let mut any_adjustment = false;
    for adj in response["adjustments"]
        .as_array()
        .into_iter()
        .flatten()
        .chain(codec_obj["adjustments"].as_array().into_iter().flatten())
    {
        if let Some(detail) = adj["detail"].as_str().filter(|s| !s.is_empty()) {
            any_adjustment = true;
            push_wrapped(&mut lines, format!("Adjustment: {detail}"));
        }
    }
    if !any_adjustment {
        lines.push("Adjustments: none".to_owned());
    }
    lines
}

fn format_workload_scheduler_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("schedule");
    let requested = response["requested"].as_str().unwrap_or("auto");
    let accels = response
        .pointer("/devices/accelerators")
        .and_then(OperationValue::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let adapters = response
        .pointer("/devices/compute/device_count")
        .and_then(OperationValue::as_u64)
        .unwrap_or(0);

    if let Some(selected) = response["selected"].as_str() {
        let honored = if response
            .pointer("/schedule/preferred_honored")
            .and_then(OperationValue::as_bool)
            .unwrap_or(false)
        {
            "yes"
        } else {
            "no"
        };
        push_wrapped(
            &mut lines,
            format!(
                "Scheduler: {action}  ·  Requested: {requested}  ·  Selected: {selected}  ·  Preferred honored: {honored}"
            ),
        );
    } else {
        push_wrapped(
            &mut lines,
            format!(
                "Scheduler: {action}  ·  Requested: {requested}  ·  Accelerators: {}  ·  Compute devices: {adapters}",
                accels.len()
            ),
        );
    }

    let width = response["workload"]["width"].as_u64().unwrap_or(0);
    let height = response["workload"]["height"].as_u64().unwrap_or(0);
    let channels = response["workload"]["channels"].as_u64().unwrap_or(0);
    let fmt = response["workload"]["format"].as_str().unwrap_or("fp16");
    let tile_cfg = response["configuration"]["tile"].as_u64().unwrap_or(0);
    let halo_cfg = response["configuration"]["halo"].as_u64().unwrap_or(0);
    let budget_ms = response["configuration"]["budget_ms"].as_f64().unwrap_or(0.0);
    push_wrapped(
        &mut lines,
        format!(
            "Workload: {width}x{height}x{channels} ({fmt})  ·  Tile: {tile_cfg} px (halo {halo_cfg} px)  ·  Frame budget: {budget_ms:.2} ms"
        ),
    );

    let budget = &response["budget"];
    let mode = budget["mode"].as_str().unwrap_or("standard");
    let ceiling = format_ceiling_human(budget["system_ceiling_bytes"].as_u64().unwrap_or(0));
    let avail = format_bytes_compact(budget["system_available_bytes"].as_u64().unwrap_or(0));
    let total = format_bytes_compact(budget["system_total_bytes"].as_u64().unwrap_or(0));
    push_wrapped(
        &mut lines,
        format!("Memory budget ({mode}): ceiling {ceiling}  ·  available {avail} of {total}"),
    );

    if let Some(schedule) = response.get("schedule").filter(|v| v.is_object()) {
        let engine = schedule["engine"].as_str().unwrap_or("CPU");
        let dispatches = schedule["total_dispatches"].as_u64().unwrap_or(0);
        let cols = schedule["tiles"]["columns"].as_u64().unwrap_or(0);
        let rows = schedule["tiles"]["rows"].as_u64().unwrap_or(0);
        let tw = schedule["tiles"]["tile"]["width"].as_u64().unwrap_or(0);
        let th = schedule["tiles"]["tile"]["height"].as_u64().unwrap_or(0);
        let batch = schedule["batch"].as_u64().unwrap_or(1);
        let sample_bytes = format_bytes_compact(schedule["per_sample_bytes"].as_u64().unwrap_or(0));
        push_wrapped(
            &mut lines,
            format!(
                "Execution plan: {engine}  ·  {dispatches} dispatch(es) ({cols}x{rows} grid, {tw}x{th} tile)  ·  Batch: {batch}  ·  Sample: {sample_bytes}"
            ),
        );

        if let Some(placements) = response["placements"].as_array().filter(|p| !p.is_empty()) {
            let summary = placements
                .iter()
                .map(|p| {
                    let pref = p["preferred"].as_str().unwrap_or("engine");
                    if p["placed"].as_bool().unwrap_or(false) {
                        let eng = p["engine"].as_str().unwrap_or("CPU");
                        let disp = p["total_dispatches"].as_u64().unwrap_or(0);
                        let tag = if p["preferred_honored"].as_bool().unwrap_or(false) {
                            ", honored"
                        } else {
                            ", fallback"
                        };
                        format!("{pref} -> {eng} ({disp} dispatches{tag})")
                    } else {
                        let err = p["error"].as_str().unwrap_or("unavailable");
                        format!("{pref} -> refused ({err})")
                    }
                })
                .collect::<Vec<_>>()
                .join("  ·  ");
            push_wrapped(&mut lines, format!("Placements: {summary}"));
        }

        if let Some(skipped) = schedule["skipped"].as_array().filter(|s| !s.is_empty()) {
            let summary = skipped
                .iter()
                .filter_map(|s| {
                    Some(format!(
                        "{} ({})",
                        s["engine"].as_str()?,
                        s["reason"].as_str()?
                    ))
                })
                .collect::<Vec<_>>()
                .join("  ·  ");
            if !summary.is_empty() {
                push_wrapped(&mut lines, format!("Skipped engines: {summary}"));
            }
        }
    }

    if accels.is_empty() {
        lines.push("Devices: CPU multicore baseline active (no discrete accelerator reported)".to_owned());
    } else {
        for accel in accels {
            let kind = accel["kind"].as_str().unwrap_or("accelerator");
            let name = accel["name"].as_str().unwrap_or("device");
            let mem = format_bytes_compact(accel["device_bytes"].as_u64().unwrap_or(0));
            let backing = match accel["backing"].as_str() {
                Some("system") => "unified",
                Some("device") => "dedicated",
                Some(_) => "unknown backing",
                None if accel["unified"] == true => "unified",
                None if accel["device_bytes"].as_u64().unwrap_or(0) > 0 => "dedicated",
                None => "unknown backing",
            };
            push_wrapped(&mut lines, format!("Device: {kind} — {name} ({mem}, {backing})"));
            if let Some(id) = accel["device_id"].as_str() {
                let headroom = accel["headroom_bytes"].as_u64()
                    .map(format_bytes_compact).unwrap_or_else(|| "unknown".into());
                let source = accel["headroom_source"].as_str().unwrap_or("unmeasured");
                push_wrapped(&mut lines, format!("{id}  ·  Headroom {headroom} ({source})"));
            }
        }
    }
    lines
}

fn format_broadcast_capture_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("status");
    push_wrapped(&mut lines, format!("Broadcast capture: {action}"));
    if let Some(mode) = response["resource_mode"].as_str() {
        push_wrapped(
            &mut lines,
            format!("Resource mode: {}", mode.to_ascii_uppercase()),
        );
    }
    if let Some(stations) = response["stations_count"].as_u64() {
        let wishlist = response["wishlist_count"].as_u64().unwrap_or(0);
        let podcasts = response["podcasts_count"].as_u64().unwrap_or(0);
        let schedules = response["schedules_count"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!(
                "Stations: {stations}  ·  Wish list: {wishlist}  ·  Podcasts: {podcasts}  ·  Schedules: {schedules}"
            ),
        );
    }
    if let Some(next_utc) = response["next_scheduled_utc"].as_str() {
        push_wrapped(&mut lines, format!("Next scheduled recording: {next_utc}"));
    }
    if let Some(station) = response["station"].as_str() {
        let tracks = response["tracks_written"].as_u64().unwrap_or(0);
        let bytes = response["bytes_received"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!("Station: {station}  ·  Tracks written: {tracks}  ·  Bytes received: {bytes}"),
        );
    }
    if let Some(downloaded) = response["downloaded"].as_u64() {
        let bytes = response["bytes_written"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!("Downloaded episodes: {downloaded}  ·  Bytes written: {bytes}"),
        );
    }
    if let Some(ran) = response["executed_count"].as_u64() {
        push_wrapped(&mut lines, format!("Due schedules executed: {ran}"));
    }
    if let Some(sched) = response["scheduler"].as_object() {
        let running = sched
            .get("running")
            .and_then(OperationValue::as_bool)
            .unwrap_or(false);
        let cont = response["continuation_mode"]
            .as_str()
            .or_else(|| sched.get("continuation_mode").and_then(OperationValue::as_str))
            .unwrap_or("one-shot-cli");
        let auto_ran = sched
            .get("auto_executed_count")
            .and_then(OperationValue::as_u64)
            .unwrap_or(0);
        let mut line = format!(
            "Schedule runner: {} ({cont})  ·  Auto-executed: {auto_ran}",
            if running { "running" } else { "stopped" }
        );
        if let Some(poll_ms) = sched.get("poll_interval_ms").and_then(OperationValue::as_u64) {
            line.push_str(&format!("  ·  Poll: {poll_ms} ms"));
        }
        push_wrapped(&mut lines, line);
    }
    lines
}

fn format_whep_studio_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let endpoint = response["endpoint"].as_str().unwrap_or("default");
    let state = response["state"].as_str().unwrap_or("active");
    let role = response["role"].as_str();
    let header = match role {
        Some("viewer") => format!("WHEP studio viewer client: {state}  ·  Name: {endpoint}"),
        _ => format!("WHEP studio viewer: {state}  ·  Endpoint: {endpoint}"),
    };
    push_wrapped(&mut lines, header);
    if let Some(url) = response["url"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Stream URL: {url}"));
    }
    if let Some(loc) = response["location"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Session location: {loc}"));
    }
    if let Some(port) = response["http_port"].as_u64() {
        push_wrapped(&mut lines, format!("Signaling port: {port}"));
    }
    if let (Some(whip), Some(whep)) = (
        response["whip_path"].as_str(),
        response["whep_path"].as_str(),
    ) {
        push_wrapped(&mut lines, format!("Routes: WHIP {whip}  ·  WHEP {whep}"));
    }
    if let Some(mode) = response["resource_mode"].as_str() {
        push_wrapped(
            &mut lines,
            format!("Resource mode: {}", mode.to_ascii_uppercase()),
        );
    }
    if let Some(fingerprint) = response["fingerprint"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("DTLS fingerprint: {fingerprint}"));
    }
    let sessions = response["sessions"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let viewers = response["viewers"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    if sessions.is_empty() && viewers.is_empty() {
        push_wrapped(&mut lines, "Active streams: none connected".to_owned());
        return lines;
    }
    for session in sessions {
        if let Some(resource) = session.as_str() {
            push_wrapped(&mut lines, format!("Stream: {resource}"));
            continue;
        }
        let resource = session["resource"].as_str().unwrap_or("unknown");
        let role_tag = session["role"].as_str().unwrap_or("stream");
        let packets = session["packets"].as_u64().unwrap_or(0);
        let lost = session["lost"].as_u64().unwrap_or(0);
        let nacks = session["nacks"].as_u64().unwrap_or(0);
        let plis = session["plis"].as_u64().unwrap_or(0);
        let frames = session["frames"].as_u64().unwrap_or(0);
        let audio = session["audio_chunks"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!(
                "Stream ({role_tag}): {resource}  ·  Frames: {frames}  ·  Audio: {audio}  ·  Packets: {packets}  ·  Lost: {lost}  ·  NACKs: {nacks}  ·  PLIs: {plis}"
            ),
        );
    }
    for viewer in viewers {
        if let Some(id) = viewer.as_str() {
            push_wrapped(&mut lines, format!("WHEP egress viewer: {id}"));
            continue;
        }
        let vid = viewer["viewer_id"].as_str().unwrap_or("unknown");
        let res = viewer["resource"].as_str().unwrap_or("unknown");
        let vpkts = viewer["video_packets"].as_u64().unwrap_or(0);
        let apkts = viewer["audio_packets"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!("WHEP egress viewer: {res}/{vid}  ·  Video pkts: {vpkts}  ·  Audio pkts: {apkts}"),
        );
    }
    lines
}

fn format_accel_kernels_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("scan");
    let platform = response["platform"].as_str().unwrap_or("host");
    let devices = response["devices"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let engines = response["engines"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    let eligible_count = engines
        .iter()
        .filter(|e| e["eligible"].as_bool().unwrap_or(false))
        .count();

    push_wrapped(
        &mut lines,
        format!(
            "Accelerator kernels: {action}  ·  Platform: {platform}  ·  Eligible engines: {eligible_count}/{}  ·  OS devices: {}",
            engines.len(),
            devices.len()
        ),
    );
    if let Some(budget) = response.get("budget").filter(|v| v.is_object()) {
        let mode = budget["mode"].as_str().unwrap_or("standard");
        let ceiling = format_ceiling_human(budget["system_ceiling_bytes"].as_u64().unwrap_or(0));
        let total = format_bytes_compact(budget["system_total_bytes"].as_u64().unwrap_or(0));
        let acc_ceiling =
            format_ceiling_human(budget["accelerator_ceiling_bytes"].as_u64().unwrap_or(0));
        let acc_total =
            format_bytes_compact(budget["accelerator_total_bytes"].as_u64().unwrap_or(0));
        let unified = budget["unified"].as_bool().unwrap_or(false);
        let acc_summary = if unified {
            "unified with system RAM".to_owned()
        } else {
            format!("accel ceiling {acc_ceiling} / {acc_total}")
        };
        push_wrapped(
            &mut lines,
            format!(
                "Memory budget ({mode}): system ceiling {ceiling} / {total}  ·  {acc_summary}"
            ),
        );
    }

    if action == "dispatch" {
        let kernel = response["kernel"].as_str().unwrap_or("Lanczos3");
        let sw = response["source"]["width"].as_u64().unwrap_or(0);
        let sh = response["source"]["height"].as_u64().unwrap_or(0);
        let sfmt = response["source"]["format"].as_str().unwrap_or("Gray8");
        let tw = response["target"]["width"].as_u64().unwrap_or(0);
        let th = response["target"]["height"].as_u64().unwrap_or(0);
        let tfmt = response["target"]["format"].as_str().unwrap_or("Gray8");
        let tile_w = response["tile"]["width"].as_u64().unwrap_or(0);
        let tile_h = response["tile"]["height"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!(
                "Dispatch: {kernel}  ·  Source: {sw}x{sh} ({sfmt}) -> Target: {tw}x{th} ({tfmt})  ·  Tile: {tile_w}x{tile_h}"
            ),
        );
        let receipt = &response["receipt"];
        let count = receipt["total_dispatches"].as_u64().unwrap_or_else(|| {
            receipt["dispatches"].as_array().map_or(0, Vec::len) as u64
        });
        let out_bytes = format_bytes_compact(receipt["output"]["bytes"].as_u64().unwrap_or(0));
        let planes = receipt["output"]["planes"].as_u64().unwrap_or(0);
        let det = if receipt["deterministic"].as_bool().unwrap_or(false) {
            "yes"
        } else {
            "no"
        };
        push_wrapped(
            &mut lines,
            format!(
                "Receipt: {count} tile dispatch(es)  ·  Output: {out_bytes} ({planes} plane(s))  ·  Deterministic: {det}"
            ),
        );
        if let Some(exec) = response.get("execution").filter(|v| v.is_object()) {
            let eng = exec["engine"].as_str().unwrap_or("CPU");
            let backend = exec["backend"].as_str().unwrap_or(eng);
            if exec["executed"].as_bool().unwrap_or(false) {
                let tiles = exec["tiles_executed"].as_u64().unwrap_or(0);
                let samples = exec["device_samples"].as_u64().unwrap_or(0);
                let max_err = exec["max_abs_diff"].as_u64().unwrap_or(0);
                let dev_budget =
                    format_ceiling_human(exec["device_budget_bytes"].as_u64().unwrap_or(0));
                let verified = if exec["verified"].as_bool().unwrap_or(false) {
                    "verified"
                } else {
                    "unverified"
                };
                push_wrapped(
                    &mut lines,
                    format!(
                        "Device execution: {backend} ({eng})  ·  {tiles} tile(s), {samples} samples  ·  {verified} (max err {max_err})  ·  Budget {dev_budget}"
                    ),
                );
            } else {
                let reason = exec["error"].as_str().unwrap_or("CPU reference fallback");
                push_wrapped(
                    &mut lines,
                    format!("Device execution: {backend} ({eng})  ·  Fallback: {reason}"),
                );
            }
        }
    }

    if action == "bind" {
        let tile_w = response["tile"]["width"].as_u64().unwrap_or(0);
        let tile_h = response["tile"]["height"].as_u64().unwrap_or(0);
        let stages = response
            .pointer("/graph/stages")
            .and_then(OperationValue::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|s| {
                        format!(
                            "{} -> {}x{}",
                            s["kernel"].as_str().unwrap_or("kernel"),
                            s["target_width"].as_u64().unwrap_or(0),
                            s["target_height"].as_u64().unwrap_or(0)
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" -> ")
            })
            .unwrap_or_default();
        push_wrapped(
            &mut lines,
            format!("Graph: {stages}  ·  Tile: {tile_w}x{tile_h}"),
        );
        for binding in response["bindings"].as_array().into_iter().flatten() {
            let eng = binding["engine"].as_str().unwrap_or("Engine");
            if binding["bound"].as_bool().unwrap_or(false) {
                let desc = binding["describe"].as_str().unwrap_or("bound");
                let nodes = binding["nodes"].as_u64().unwrap_or(0);
                push_wrapped(&mut lines, format!("Binding {eng}: {desc} ({nodes} node(s))"));
            } else {
                let err = binding["error"].as_str().unwrap_or("unavailable");
                push_wrapped(&mut lines, format!("Binding {eng}: unbound — {err}"));
            }
        }
    }

    for eng in engines {
        let name = eng["engine"].as_str().unwrap_or("Engine");
        let status = if eng["eligible"].as_bool().unwrap_or(false) {
            "eligible"
        } else if eng["present"].as_bool().unwrap_or(false) {
            "disabled"
        } else {
            "not present"
        };
        let vec_bytes = eng["vector_bytes"].as_u64().unwrap_or(0);
        let vector = if vec_bytes == 0 { "unknown".to_owned() } else { format!("{vec_bytes} B") };
        let device_bytes = eng["device_bytes"].as_u64().unwrap_or(0);
        let mem_label = if device_bytes > 0 {
            format_bytes_compact(device_bytes)
        } else {
            "unmeasured".to_owned()
        };
        let wg = eng["workgroup"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_u64().unwrap_or(1).to_string())
                    .collect::<Vec<_>>()
                    .join("x")
            })
            .unwrap_or_else(|| "1x1x1".to_owned());
        push_wrapped(
            &mut lines,
            format!(
                "Engine {name}: {status}  ·  VRAM: {mem_label}  ·  Vector width: {vector}  ·  Workgroup: {wg}"
            ),
        );
    }
    lines
}

fn health_rung_line(rungs: &OperationValue) -> String {
    let rungs = rungs.as_array().map_or(&[][..], Vec::as_slice);
    if rungs.is_empty() {
        return "no rungs set".to_owned();
    }
    let rates = rungs
        .iter()
        .filter_map(OperationValue::as_u64)
        .map(|rate| format!("{rate}"))
        .collect::<Vec<_>>()
        .join(" ");
    format!("{rates} kbps")
}

fn health_reading_line(sample: &OperationValue) -> String {
    let sources = sample
        .get("measurement_sources")
        .and_then(OperationValue::as_object);
    let origin_tag = |key: &str| match sources
        .and_then(|map| map.get(key))
        .and_then(OperationValue::as_str)
    {
        Some("local_estimate") => " (local est.)",
        Some("receiver_measured") => " (rx)",
        _ => "",
    };
    let fmt_f = |key: &str, prec: usize, suffix: &str| match sample[key].as_f64() {
        Some(v) => format!("{v:.prec$}{suffix}{}", origin_tag(key)),
        None => "n/a".to_owned(),
    };
    let fmt_u = |key: &str, suffix: &str| match sample[key].as_u64() {
        Some(v) => format!("{v}{suffix}{}", origin_tag(key)),
        None => "n/a".to_owned(),
    };
    format!(
        "RTT {}  ·  jitter {}  ·  loss {}  ·  {}  ·  {} dropped frames  ·  buffer {}",
        fmt_f("rtt_ms", 1, " ms"),
        fmt_f("jitter_ms", 1, " ms"),
        fmt_f("packet_loss_percent", 2, "%"),
        fmt_f("bitrate_kbps", 0, " kbps"),
        fmt_u("dropped_frames", ""),
        fmt_f("send_buffer_percent", 0, "%")
    )
}

fn health_ladder_line(destination: &OperationValue) -> String {
    let step = destination["rungs_per_step"].as_u64().unwrap_or(1);
    format!(
        "Ladder: rung {} of {}  ·  {} kbps  ·  step {}  ·  {} step-downs, {} step-ups",
        destination["rung"].as_u64().unwrap_or(0) + 1,
        destination["rungs"].as_array().map_or(0, |rungs| rungs.len() as u64),
        destination["kbps"].as_u64().unwrap_or(0),
        step,
        destination["step_downs"].as_u64().unwrap_or(0),
        destination["step_ups"].as_u64().unwrap_or(0)
    )
}

fn health_decision_lines(decision: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = decision["action"].as_str().unwrap_or("");
    if action == "unchanged" {
        return lines;
    }
    let verb = if action == "stepped_down" {
        "Stepped down"
    } else {
        "Stepped up"
    };
    push_wrapped(
        &mut lines,
        format!(
            "{verb}: {} -> {} kbps on sample {}",
            decision["kbps_before"].as_u64().unwrap_or(0),
            decision["kbps_after"].as_u64().unwrap_or(0),
            decision["sequence"].as_u64().unwrap_or(0)
        ),
    );
    for reason in decision["reasons"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
        if let Some(reason) = reason.as_str() {
            push_wrapped(&mut lines, format!("  {reason}"));
        }
    }
    lines
}

fn health_thresholds_lines(thresholds: &OperationValue, watched: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let read = |key: &str| thresholds[key].as_f64().unwrap_or(0.0);
    let count = |key: &str| thresholds[key].as_u64().unwrap_or(0);
    push_wrapped(
        &mut lines,
        format!(
            "Step down at RTT {:.1} ms, jitter {:.1} ms, loss {:.2}%, {} dropped frames, buffer {:.0}%",
            read("rtt_step_down_ms"),
            read("jitter_step_down_ms"),
            read("packet_loss_step_down_percent"),
            count("dropped_frames_step_down"),
            read("send_buffer_step_down_percent")
        ),
    );
    push_wrapped(
        &mut lines,
        format!(
            "Step up only below RTT {:.1} ms, jitter {:.1} ms, loss {:.2}%, {} dropped frames, buffer {:.0}% after {} clean readings",
            read("rtt_step_up_ms"),
            read("jitter_step_up_ms"),
            read("packet_loss_step_up_percent"),
            count("dropped_frames_step_up"),
            read("send_buffer_step_up_percent"),
            count("stable_samples_before_step_up")
        ),
    );
    let watched = watched.as_array().map_or(&[][..], Vec::as_slice);
    let watched = if watched.is_empty() {
        "none".to_owned()
    } else {
        watched
            .iter()
            .filter_map(OperationValue::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    };
    push_wrapped(&mut lines, format!("Watched quantities: {watched}"));
    lines
}

fn health_status_destination_lines(destination: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let count = |key: &str| destination[key].as_u64().unwrap_or(0);
    push_wrapped(
        &mut lines,
        format!(
            "{}  ·  {}  ·  {} of {} readings  ·  rung {} at {} kbps",
            destination["name"].as_str().unwrap_or(""),
            destination["protocol"].as_str().unwrap_or(""),
            count("samples"),
            if destination["uncapped"].as_bool().unwrap_or(false) {
                "uncapped".to_owned()
            } else {
                format!("{}", count("ring_capacity"))
            },
            count("rung") + 1,
            count("kbps")
        ),
    );
    if let Some(url) = destination["url"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("  Ingest: {url}"));
    }
    if let Some(latest) = destination["latest"].as_object() {
        push_wrapped(
            &mut lines,
            format!("  {}", health_reading_line(&OperationValue::Object(latest.clone()))),
        );
    }
    let advisories = destination["advisories"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    match destination["healthy"].as_bool() {
        Some(true) => push_wrapped(&mut lines, "  Healthy".to_owned()),
        Some(false) => {
            push_wrapped(&mut lines, "  Unhealthy".to_owned());
            for advisory in advisories {
                if let Some(advisory) = advisory.as_str() {
                    push_wrapped(&mut lines, format!("    {advisory}"));
                }
            }
        }
        None => push_wrapped(&mut lines, "  No reading held".to_owned()),
    }
    lines
}

/// Turn a stream health result into the lines the operations page shows.
fn format_stream_health_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    match response["action"].as_str().unwrap_or("") {
        "watch" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Watching {} over {}",
                    response["destination"].as_str().unwrap_or(""),
                    response["protocol"].as_str().unwrap_or("")
                ),
            );
            if let Some(url) = response["url"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Ingest: {url}"));
            }
            push_wrapped(
                &mut lines,
                format!(
                    "Ladder rungs: {}  ·  Ring holds {} readings",
                    health_rung_line(&response["rungs"]),
                    response["ring_capacity"].as_u64().unwrap_or(0)
                ),
            );
        }
        "unwatch" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Stopped watching {}  ·  {} destinations left",
                    response["destination"].as_str().unwrap_or(""),
                    response["destination_count"].as_u64().unwrap_or(0)
                ),
            );
        }
        "sample" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Sample {} of {} on {}",
                    response["sample"]["sequence"].as_u64().unwrap_or(0),
                    response["destination"].as_str().unwrap_or(""),
                    response["protocol"].as_str().unwrap_or("")
                ),
            );
            if let Some(sample) = response["sample"].as_object() {
                push_wrapped(
                    &mut lines,
                    health_reading_line(&OperationValue::Object(sample.clone())),
                );
            }
            if let Some(decision) = response["decision"].as_object() {
                lines.extend(health_decision_lines(&OperationValue::Object(decision.clone())));
            }
            push_wrapped(
                &mut lines,
                format!(
                    "{}  ·  {} kbps",
                    health_ladder_line(response),
                    response["kbps"].as_u64().unwrap_or(0)
                ),
            );
        }
        "ladder" | "reset" => {
            push_wrapped(
                &mut lines,
                format!(
                    "{}: {}",
                    response["destination"].as_str().unwrap_or(""),
                    health_ladder_line(response)
                ),
            );
        }
        "thresholds" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Levels for {}:",
                    response["destination"].as_str().unwrap_or("")
                ),
            );
            lines.extend(health_thresholds_lines(
                &response["thresholds"],
                &response["watched_metrics"],
            ));
        }
        "evaluate" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Evaluated {} readings on {}",
                    response["samples_read"].as_u64().unwrap_or(0),
                    response["destination"].as_str().unwrap_or("")
                ),
            );
            if response["decisions"].as_array().map_or(true, Vec::is_empty) {
                push_wrapped(&mut lines, "No decisions taken".to_owned());
            }
            for decision in response["decisions"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
                lines.extend(health_decision_lines(decision));
            }
            push_wrapped(&mut lines, health_ladder_line(response));
        }
        "window" => {
            let samples = response["samples"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            if samples.is_empty() {
                push_wrapped(&mut lines, "No readings held".to_owned());
            } else {
                push_wrapped(
                    &mut lines,
                    format!(
                        "{} readings on {}  ·  ring holds {}{}",
                        samples.len(),
                        response["protocol"].as_str().unwrap_or(""),
                        if response["uncapped"].as_bool().unwrap_or(false) {
                            "everything".to_owned()
                        } else {
                            format!("{}", response["ring_capacity"].as_u64().unwrap_or(0))
                        },
                        if response["uncapped"].as_bool().unwrap_or(false) {
                            String::new()
                        } else {
                            " readings".to_owned()
                        }
                    ),
                );
                for sample in samples {
                    push_wrapped(&mut lines, health_reading_line(sample));
                }
            }
        }
        "protocol" => {
            let protocols = response["protocols"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            if protocols.is_empty() {
                push_wrapped(&mut lines, "No readings held".to_owned());
            }
            for protocol in protocols {
                let legs = protocol["destinations"].as_array().map(Vec::as_slice).unwrap_or(&[]);
                push_wrapped(
                    &mut lines,
                    format!(
                        "{}: {} destination(s)  ·  {}",
                        protocol["protocol"].as_str().unwrap_or(""),
                        legs.len(),
                        if protocol["healthy"].as_bool().unwrap_or(false) {
                            "healthy"
                        } else {
                            "needs attention"
                        }
                    ),
                );
                for leg in legs {
                    let name = leg["destination"].as_str().unwrap_or("");
                    if let Some(sample) = leg["sample"].as_object() {
                        push_wrapped(
                            &mut lines,
                            format!(
                                "  {name}  ·  {}",
                                health_reading_line(&OperationValue::Object(sample.clone()))
                            ),
                        );
                    }
                    for advisory in leg["verdict"]["advisories"]
                        .as_array()
                        .map(Vec::as_slice)
                        .unwrap_or(&[])
                    {
                        if let Some(advisory) = advisory.as_str() {
                            push_wrapped(&mut lines, format!("    {advisory}"));
                        }
                    }
                }
            }
        }
        "clear" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Cleared the readings of {}  ·  0 readings held",
                    response["destination"].as_str().unwrap_or("")
                ),
            );
        }
        "status" => {
            let destinations = response["destinations"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if destinations.is_empty() {
                push_wrapped(&mut lines, "No destinations watched".to_owned());
            }
            for destination in destinations {
                lines.extend(health_status_destination_lines(destination));
            }
        }
        other => push_wrapped(&mut lines, format!("Stream health: {other}")),
    }
    lines
}

/// Turn a JPEG 2000 / Motion JPEG 2000 result into contract-bound lines for
/// the Operations panel via `widget.disc-library.jpeg2000-codec` (`jpeg2000_widgets`).
fn format_jpeg2000_lines(response: &OperationValue) -> Vec<String> {
    let view = crate::jpeg2000_widgets::Jpeg2000WidgetView::from_operation_json(response);
    let mut lines = Vec::new();
    for line in view.render_lines() {
        push_wrapped(&mut lines, line);
    }
    lines
}

/// Turn a chapter marker result into the lines the operations page shows.
fn format_live_chapter_marker_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    if response["recording"].is_boolean() {
        let state = if response["recording"].as_bool().unwrap_or(false) {
            "running"
        } else {
            "stopped"
        };
        let markers = response["marker_count"].as_u64().unwrap_or(0);
        let paused = response["paused"].as_bool().unwrap_or(false);
        push_wrapped(
            &mut lines,
            format!(
                "Recording {state}  ·  {markers} chapter marker{}  ·  paused: {paused}",
                if markers == 1 { "" } else { "s" }
            ),
        );
        if let Some(markers) = response["markers"].as_array() {
            for marker in markers {
                let at = marker["at_ms"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!(
                        "  #{}  {}  {}",
                        marker["id"].as_u64().unwrap_or(0),
                        format_duration_ms(at),
                        marker["label"].as_str().unwrap_or("")
                    ),
                );
            }
        }
        if let Some(path) = response["output"].as_str() {
            push_wrapped(&mut lines, format!("File: {path}"));
        }
        if let Some(path) = response["journal"].as_str() {
            push_wrapped(&mut lines, format!("Journal: {path}"));
        }
        return lines;
    }
    if let Some(markers) = response["markers"].as_array() {
        push_wrapped(
            &mut lines,
            format!(
                "{} chapter marker{} on the recording.",
                markers.len(),
                if markers.len() == 1 { "" } else { "s" }
            ),
        );
        for marker in markers {
            let at = marker["at_ms"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!(
                    "  #{}  {}  {}",
                    marker["id"].as_u64().unwrap_or(0),
                    format_duration_ms(at),
                    marker["label"].as_str().unwrap_or("")
                ),
            );
        }
        return lines;
    }
    if let Some(recordings) = response["recordings"].as_array() {
        push_wrapped(
            &mut lines,
            format!(
                "{} unfinished recording{} found for recovery.",
                recordings.len(),
                if recordings.len() == 1 { "" } else { "s" }
            ),
        );
        for entry in recordings {
            let count = entry["marker_count"].as_u64().unwrap_or(0);
            let media_state = if entry["media_present"].as_bool().unwrap_or(false) {
                "media present"
            } else {
                "media missing"
            };
            push_wrapped(
                &mut lines,
                format!(
                    "  {}  ·  {count} marker{}  ·  {media_state}",
                    entry["recording"].as_str().unwrap_or(""),
                    if count == 1 { "" } else { "s" }
                ),
            );
        }
        return lines;
    }
    if let Some(finalized) = response["finalized"].as_array() {
        push_wrapped(
            &mut lines,
            format!(
                "{} unfinished recording{} finalized.",
                finalized.len(),
                if finalized.len() == 1 { "" } else { "s" }
            ),
        );
        for entry in finalized {
            let chapters = entry["chapters"].as_u64().unwrap_or(0);
            let detail = if let Some(note) = entry["note"].as_str() {
                note.to_owned()
            } else if let Some(dur) = entry["duration_ms"].as_u64() {
                format!("duration {}", format_duration_ms(dur))
            } else {
                "finalized".to_owned()
            };
            push_wrapped(
                &mut lines,
                format!(
                    "  {}  ·  {chapters} chapter{}  ·  {detail}",
                    entry["recording"].as_str().unwrap_or(""),
                    if chapters == 1 { "" } else { "s" }
                ),
            );
        }
        return lines;
    }
    if let Some(written) = response["chapters"].as_u64() {
        push_wrapped(
            &mut lines,
            format!(
                "{written} chapter{} written into {}.",
                if written == 1 { "" } else { "s" },
                response["output"].as_str().unwrap_or("the recording")
            ),
        );
        if let Some(list) = response["chapter_list"].as_array() {
            for chapter in list {
                let start = chapter["start_ms"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!(
                        "  {}  {}",
                        format_duration_ms(start),
                        chapter["label"].as_str().unwrap_or("")
                    ),
                );
            }
        }
        return lines;
    }
    if let Some(action) = response["action"].as_str() {
        if matches!(action, "pause" | "resume") {
            let paused_ms = response["paused_ms"].as_u64().unwrap_or(0);
            let verb = if action == "pause" { "paused" } else { "resumed" };
            push_wrapped(
                &mut lines,
                format!(
                    "Recording {verb}  ·  total paused {}.",
                    format_duration_ms(paused_ms)
                ),
            );
            return lines;
        }
    }
    let marker_obj = response
        .get("marker")
        .filter(|v| v.is_object())
        .unwrap_or(response);
    if let Some(id) = marker_obj["id"].as_u64() {
        let verb = match response["action"].as_str() {
            Some("rename_marker") => "Renamed chapter marker",
            Some("remove_marker") => "Removed chapter marker",
            _ => "Chapter marker",
        };
        push_wrapped(
            &mut lines,
            format!(
                "{verb} #{id} at {} labelled {}.",
                format_duration_ms(marker_obj["at_ms"].as_u64().unwrap_or(0)),
                marker_obj["label"].as_str().unwrap_or("")
            ),
        );
        return lines;
    }
    if let Some(at) = response["at_ms"].as_u64() {
        push_wrapped(
            &mut lines,
            format!("Recording split at {}.", format_duration_ms(at)),
        );
        return lines;
    }
    lines
}

fn format_codec_widgets_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let enc = &response["encoder"];
    let telem = &response["state"]["widget.disc-library.encoder-telemetry"];
    let hdr = &response["state"]["widget.disc-library.hdr-color"];

    let telem_state = telem["state"].as_str().unwrap_or("measured");
    let platform = enc["platform"].as_str().unwrap_or("Host encoder");
    let codec = enc["codec"].as_str().unwrap_or("HEVC");
    let pix_fmt = enc["pixel_format"].as_str().unwrap_or("NV12");
    let depth = enc["bit_depth"].as_u64().unwrap_or(8);
    let rc = enc["rate_control"].as_str().unwrap_or("variable bitrate");
    push_wrapped(
        &mut lines,
        format!(
            "Encoder telemetry ({telem_state}): {platform}  ·  Negotiated: {codec} {pix_fmt} ({depth}-bit, {rc})"
        ),
    );

    let m_enc = enc["measured_encoder"].as_str().unwrap_or("H.264");
    let mw = enc["measurement"]["width"].as_u64().unwrap_or(0);
    let mh = enc["measurement"]["height"].as_u64().unwrap_or(0);
    let mf = enc["measurement"]["frames"].as_u64().unwrap_or(0);
    let m_bytes = enc["measured_bytes"].as_u64().unwrap_or(0);
    let m_kbps = enc["measured_bitrate_kbps"].as_u64().unwrap_or(0);
    push_wrapped(
        &mut lines,
        format!(
            "Measured run: {m_enc} {mw}x{mh} ({mf} frames)  ·  {m_bytes} bytes  ·  {m_kbps} kbps"
        ),
    );

    if let Some(rows) = telem["rows"].as_array() {
        let lookup = |field: &str| -> Option<&str> {
            rows.iter()
                .find(|r| r["field"].as_str() == Some(field))
                .and_then(|r| r["value"].as_str())
        };
        let mut parts = Vec::new();
        if let Some(v) = lookup("target_rate") {
            parts.push(format!("target {v}"));
        }
        if let Some(v) = lookup("maximum_rate") {
            parts.push(format!("max {v}"));
        }
        if let Some(v) = lookup("buffer") {
            parts.push(format!("buffer {v}"));
        }
        if let Some(v) = lookup("quantizer_range") {
            parts.push(format!("QP {v}"));
        }
        if let Some(v) = lookup("quantizer") {
            parts.push(format!("settled QP {v}"));
        }
        if let Some(v) = lookup("keyframe_interval") {
            parts.push(format!("keyframe {v}"));
        }
        if !parts.is_empty() {
            push_wrapped(&mut lines, format!("Telemetry: {}", parts.join("  ·  ")));
        }
    }

    if response["stream"].is_object() {
        let scodec = response["stream"]["codec"]
            .as_str()
            .unwrap_or("stream")
            .to_uppercase();
        let sbytes = response["stream"]["bytes"].as_u64().unwrap_or(0);
        let spath = response["stream"]["path"].as_str().unwrap_or("");
        let mut stream_line = format!("Stream: {scodec}  ·  {sbytes} bytes");
        if let Some(seq) = response["stream"]
            .get("sequence_header")
            .filter(|v| v.is_object())
        {
            let w = seq["width"].as_u64().unwrap_or(0);
            let h = seq["height"].as_u64().unwrap_or(0);
            let bd = seq["bit_depth"].as_u64().unwrap_or(8);
            let prof = seq["profile_name"].as_str().unwrap_or("main");
            stream_line.push_str(&format!("  ·  {w}x{h} {bd}-bit ({prof})"));
        }
        if !spath.is_empty() {
            stream_line.push_str(&format!("  ·  {spath}"));
        }
        push_wrapped(&mut lines, stream_line);
    } else {
        lines.push("Stream: none presented".to_owned());
    }

    let hdr_state = hdr["state"].as_str().unwrap_or("unreported");
    if let Some(rows) = hdr["rows"].as_array().filter(|r| !r.is_empty()) {
        let summary = rows
            .iter()
            .filter_map(|r| {
                let field = r["field"].as_str()?.replace('_', " ");
                let val = r["value"].as_str()?;
                Some(format!("{field}: {val}"))
            })
            .collect::<Vec<_>>()
            .join("  ·  ");
        push_wrapped(&mut lines, format!("HDR & colour ({hdr_state}): {summary}"));
    }

    if let Some(outcomes) = response["outcomes"].as_array().filter(|o| !o.is_empty()) {
        let summary = outcomes
            .iter()
            .filter_map(|o| {
                Some(format!(
                    "{} -> {} ({})",
                    o["command"].as_str()?,
                    o["outcome"].as_str()?,
                    o["state"].as_str().unwrap_or("ok")
                ))
            })
            .collect::<Vec<_>>()
            .join("  ·  ");
        if !summary.is_empty() {
            push_wrapped(&mut lines, format!("Commands: {summary}"));
        }
    }
    lines
}

fn format_library_catalog_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("status");
    let catalog = &response["catalog"];
    let entries = catalog["entries"].as_u64().unwrap_or(0);
    let movies = catalog["movies"].as_u64().unwrap_or(0);
    let episodes = catalog["episodes"].as_u64().unwrap_or(0);
    let missing_count = catalog["missing"]
        .as_u64()
        .unwrap_or_else(|| response["missing"].as_array().map_or(0, Vec::len) as u64);
    let catalog_dir = response["catalog_dir"].as_str().unwrap_or("");
    let integrity = &response["journal_integrity"];
    let integrity_state = integrity["state"].as_str().unwrap_or("clean");

    let push_integrity_warnings = |out: &mut Vec<String>| {
        if let Some(qfile) = integrity["quarantined_file"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            push_wrapped(out, format!("Quarantine file: {qfile}"));
        }
        if let Some(warnings) = integrity["warnings"].as_array() {
            for warning in warnings {
                if let Some(text) = warning.as_str().filter(|s| !s.is_empty()) {
                    push_wrapped(out, format!("Warning: {text}"));
                }
            }
        }
    };

    let push_titles_and_duplicates = |out: &mut Vec<String>| {
        let exact = response["duplicates"]["exact"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let probable = response["duplicates"]["probable"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let quality = response["quality_duplicates"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        push_wrapped(
            out,
            format!(
                "Duplicates: {} exact content  ·  {} matching structure  ·  {} quality group(s)",
                exact.len(),
                probable.len(),
                quality.len()
            ),
        );
        for group in exact {
            let keeper = group["keeper"].as_str().unwrap_or("unknown");
            let count = group["files"].as_array().map_or(0, Vec::len);
            push_wrapped(
                out,
                format!("Exact duplicate: {count} file(s)  ·  Keeper: {keeper}"),
            );
        }
        for group in probable {
            let keeper = group["keeper"].as_str().unwrap_or("unknown");
            let count = group["files"].as_array().map_or(0, Vec::len);
            push_wrapped(
                out,
                format!("Probable duplicate: {count} file(s)  ·  Keeper: {keeper}"),
            );
        }
        if let Some(missing_items) = response["missing"].as_array().filter(|m| !m.is_empty()) {
            for item in missing_items {
                let title = item["title"].as_str().unwrap_or("Unknown title");
                let name = item["name"].as_str().unwrap_or("");
                let path = item["path"].as_str().unwrap_or(name);
                push_wrapped(out, format!("Missing: {title}  ·  {path}"));
            }
        }
        if let Some(titles) = response["titles"].as_array() {
            for item in titles {
                let title = item["title"].as_str().unwrap_or("Untitled");
                let is_episode = item["episode"].as_bool().unwrap_or(false);
                let is_missing = item["missing"].as_bool().unwrap_or(false);
                let file_count = item["files"].as_array().map_or(0, Vec::len);
                let missing_files = item["missing_files"].as_array().map_or(0, Vec::len);
                if is_missing {
                    let names = item["missing_files"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|f| f["name"].as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    push_wrapped(
                        out,
                        format!("Missing title: {title}  ·  file removed ({names})"),
                    );
                } else if is_episode {
                    let seasons = item["seasons"].as_array().map_or(0, Vec::len);
                    let repeated = item["repeated"].as_array().map_or(0, Vec::len);
                    let mut detail =
                        format!("Show: {title}  ·  {file_count} file(s) across {seasons} season(s)");
                    if repeated > 0 {
                        detail.push_str(&format!("  ·  {repeated} repeated episode(s)"));
                    }
                    if missing_files > 0 {
                        detail.push_str(&format!("  ·  {missing_files} missing copy"));
                    }
                    push_wrapped(out, detail);
                } else {
                    let mut detail = format!("Movie: {title}  ·  {file_count} file(s)");
                    if missing_files > 0 {
                        detail.push_str(&format!("  ·  {missing_files} missing copy"));
                    }
                    push_wrapped(out, detail);
                }
            }
        }
        if let Some(series_list) = response["series"].as_array() {
            for show in series_list {
                let show_name = show["show"].as_str().unwrap_or("Show");
                for season in show["seasons"].as_array().into_iter().flatten() {
                    let num = season["season"].as_u64().unwrap_or(0);
                    let eps = season["episodes"].as_array().map_or(0, Vec::len);
                    let gaps = season["missing"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(OperationValue::as_u64)
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>();
                    if !gaps.is_empty() {
                        push_wrapped(
                            out,
                            format!(
                                "Series {show_name} Season {num:02}: {eps} present  ·  missing episode(s): {}",
                                gaps.join(", ")
                            ),
                        );
                    }
                }
            }
        }
    };

    match action {
        "scan" => {
            let scan = &response["scan"];
            let added = scan["added"].as_u64().unwrap_or(0);
            let updated = scan["updated"].as_u64().unwrap_or(0);
            let unchanged = scan["unchanged"].as_u64().unwrap_or(0);
            let removed = scan["removed"].as_u64().unwrap_or(0);
            let digests = scan["digests_taken"].as_u64().unwrap_or(0);
            let mut header = format!(
                "Library catalog scan: {entries} present ({movies} movie(s), {episodes} episode(s))"
            );
            if missing_count > 0 {
                header.push_str(&format!("  ·  {missing_count} missing"));
            }
            push_wrapped(&mut lines, header);
            push_wrapped(
                &mut lines,
                format!(
                    "Changes: +{added} added  ·  {updated} updated  ·  {unchanged} unchanged  ·  {removed} removed  ·  {digests} digest(s) taken"
                ),
            );
            if let Some(root) = response["root"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Library root: {root}"));
            }
            if !catalog_dir.is_empty() {
                push_wrapped(&mut lines, format!("Catalog folder: {catalog_dir}"));
            }
            push_titles_and_duplicates(&mut lines);
            if let Some(errors) = scan["errors"].as_array() {
                for err in errors {
                    if let Some(msg) = err.as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("Error: {msg}"));
                    }
                }
            }
            push_integrity_warnings(&mut lines);
        }
        "report" => {
            let state_exists = catalog["exists"].as_bool().unwrap_or(entries > 0 || missing_count > 0);
            if !state_exists && entries == 0 && missing_count == 0 {
                push_wrapped(
                    &mut lines,
                    "Library catalog report: empty catalog (no state saved yet)",
                );
            } else {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Library catalog report: {entries} present ({movies} movie(s), {episodes} episode(s))  ·  {missing_count} missing"
                    ),
                );
            }
            if !catalog_dir.is_empty() {
                push_wrapped(&mut lines, format!("Catalog folder: {catalog_dir}"));
            }
            push_titles_and_duplicates(&mut lines);
        }
        "save" => {
            let size = response["size"].as_u64().unwrap_or(0);
            let journal_len = response["journal"].as_array().map_or(0, Vec::len);
            push_wrapped(
                &mut lines,
                format!(
                    "Library catalog save: verified and committed  ·  Size: {}  ·  Journal: {journal_len} record(s)",
                    format_byte_count(size)
                ),
            );
            if let Some(src) = response["source"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Source: {src}"));
            }
            if let Some(dst) = response["destination"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Destination: {dst}"));
            }
            if let Some(digest) = response["digest"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("SHA-256: {digest}"));
            }
            if !catalog_dir.is_empty() {
                push_wrapped(&mut lines, format!("Catalog folder: {catalog_dir}"));
            }
            push_integrity_warnings(&mut lines);
        }
        "recover" => {
            let recovered = response["recovered"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!(
                    "Library catalog recovery: {recovered} job(s) processed  ·  Journal: {}",
                    integrity_state.replace('_', " ")
                ),
            );
            if !catalog_dir.is_empty() {
                push_wrapped(&mut lines, format!("Catalog folder: {catalog_dir}"));
            }
            push_integrity_warnings(&mut lines);
            let jobs = response["jobs"].as_array().map(Vec::as_slice).unwrap_or(&[]);
            if jobs.is_empty() {
                lines.push("No save jobs found in the journal.".to_owned());
            } else {
                for job in jobs {
                    let id = job["job"].as_str().unwrap_or("job");
                    let outcome = job["action"].as_str().unwrap_or("Unknown");
                    let detail = job["detail"].as_str().unwrap_or("");
                    let dest = job["destination"].as_str().unwrap_or("");
                    push_wrapped(
                        &mut lines,
                        format!("Job {id}: {outcome}  ·  {detail}  ·  {dest}"),
                    );
                }
            }
        }
        "status" => {
            let jobs = response["jobs"].as_u64().unwrap_or(0);
            let state_exists = catalog["exists"].as_bool().unwrap_or(entries > 0);
            push_wrapped(
                &mut lines,
                format!(
                    "Library catalog status: {entries} present ({movies} movie(s), {episodes} episode(s), {missing_count} missing)  ·  {jobs} journal record(s)"
                ),
            );
            if !catalog_dir.is_empty() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Catalog folder: {catalog_dir}  ·  State: {}",
                        if state_exists { "saved" } else { "not created yet" }
                    ),
                );
            }
            push_wrapped(
                &mut lines,
                format!("Journal integrity: {}", integrity_state.replace('_', " ")),
            );
            if let Some(states) = response["job_states"].as_object().filter(|m| !m.is_empty()) {
                let summary = states
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", v.as_u64().unwrap_or(0)))
                    .collect::<Vec<_>>()
                    .join("  ·  ");
                push_wrapped(&mut lines, format!("Job states: {summary}"));
            }
            push_integrity_warnings(&mut lines);
            if let Some(records) = response["journal"].as_array() {
                for rec in records {
                    let id = rec["job"].as_str().unwrap_or("job");
                    let state = rec["state"].as_str().unwrap_or("unknown");
                    let dest = rec["destination"].as_str().unwrap_or("");
                    let note = rec["note"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(|n| format!("  ·  {n}"))
                        .unwrap_or_default();
                    push_wrapped(&mut lines, format!("Record {id}: {state}  ·  {dest}{note}"));
                }
            }
        }
        other => {
            push_wrapped(&mut lines, format!("Library catalog ({other}): complete"));
            if !catalog_dir.is_empty() {
                push_wrapped(&mut lines, format!("Catalog folder: {catalog_dir}"));
            }
        }
    }
    lines
}

/// One value as the projector panel shows it, never as raw JSON.
fn output_projector_value_text(value: &OperationValue) -> String {
    match value {
        OperationValue::String(text) => text.clone(),
        OperationValue::Bool(flag) => flag.to_string(),
        OperationValue::Number(number) => number.to_string(),
        OperationValue::Null => "none".to_owned(),
        OperationValue::Array(items) => format!("{} item(s)", items.len()),
        OperationValue::Object(_) => "nested value".to_owned(),
    }
}

/// The lines one projector session carries: its identity, its geometry, the
/// switches it runs with and the frame it wrote last.
fn format_output_projector_session_lines(label: &str, session: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let id = session["id"].as_str().unwrap_or("—");
    let mode = session["mode"].as_str().unwrap_or("—");
    let source = session["source"].as_str().unwrap_or("—");
    lines.push(format!("{label}: {id}  ·  {mode}  ·  source: {source}"));
    let width = session["width"].as_i64().unwrap_or(0);
    let height = session["height"].as_i64().unwrap_or(0);
    let x = session["x"].as_i64().unwrap_or(0);
    let y = session["y"].as_i64().unwrap_or(0);
    lines.push(format!("Geometry: {width}x{height} at {x},{y}"));
    match &session["monitor"] {
        OperationValue::Number(index) => lines.push(format!("Monitor: {index}")),
        OperationValue::String(name) => lines.push(format!("Monitor: {name}")),
        _ => {}
    }
    if let Some(style) = session["style"].as_str() {
        lines.push(format!("Style: {style}"));
    }
    let mut flags = Vec::new();
    for (key, name) in [
        ("always_on_top", "always on top"),
        ("hide_cursor", "hide cursor"),
        ("save_on_exit", "save on exit"),
        ("resizable", "resizable"),
        ("aspect_locked", "aspect locked"),
        ("safe_guides", "safe guides"),
    ] {
        if session[key].as_bool().unwrap_or(false) {
            flags.push(name);
        }
    }
    lines.push(format!(
        "Flags: {}",
        if flags.is_empty() {
            "none".to_owned()
        } else {
            flags.join("  ·  ")
        }
    ));
    let badge = session["badge"].as_str().unwrap_or("");
    lines.push(format!(
        "Badge: {}",
        if badge.is_empty() {
            "none".to_owned()
        } else {
            badge.to_owned()
        }
    ));
    lines.push(format!(
        "Frames: {}",
        session["frames"].as_u64().unwrap_or(0)
    ));
    if let Some(frame) = session["last_frame"].as_object() {
        let path = frame["path"].as_str().unwrap_or("—");
        let width = frame["width"].as_u64().unwrap_or(0);
        let height = frame["height"].as_u64().unwrap_or(0);
        let format = frame["format"].as_str().unwrap_or("—");
        let bytes = frame["bytes"].as_u64().unwrap_or(0);
        lines.push(format!(
            "Last frame: {path}  ·  {width}x{height} {format}  ·  {}",
            format_bytes_human(bytes)
        ));
    }
    lines
}

/// The lines the effective projector settings carry, each with the layer it
/// came from.
fn format_output_projector_settings_lines(settings: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(entries) = settings.as_object() {
        for (field, entry) in entries {
            let value = entry
                .get("value")
                .map(output_projector_value_text)
                .unwrap_or_else(|| "—".to_owned());
            let origin = entry
                .get("origin")
                .and_then(OperationValue::as_str)
                .filter(|origin| !origin.is_empty())
                .map(|origin| format!(" ({origin})"))
                .unwrap_or_default();
            lines.push(format!("Setting: {field} = {value}{origin}"));
        }
    }
    lines
}

/// The lines the native window report carries: the window the projector
/// owns on the display server, and the switches that window runs with.
fn format_output_projector_window_lines(window: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    if window.get("native").and_then(OperationValue::as_bool) != Some(true) {
        let reason = window["reason"]
            .as_str()
            .unwrap_or("this host offers no display for it");
        lines.push(format!("Window: none  ·  {reason}"));
        return lines;
    }
    let id = window["window_id"].as_u64().unwrap_or(0);
    let style = window["style"].as_str().unwrap_or("—");
    let shown = if window["shown"].as_bool().unwrap_or(false) {
        "shown"
    } else {
        "not shown"
    };
    lines.push(format!("Window: 0x{id:x}  ·  {style}  ·  {shown}"));
    let mut flags = Vec::new();
    for (key, name) in [
        ("always_on_top", "always on top"),
        ("hide_cursor", "hide cursor"),
        ("resizable", "resizable"),
    ] {
        if window[key].as_bool().unwrap_or(false) {
            flags.push(name);
        }
    }
    lines.push(format!(
        "Window flags: {}",
        if flags.is_empty() {
            "none".to_owned()
        } else {
            flags.join("  ·  ")
        }
    ));
    lines
}

/// The human-readable lines one output projector response carries. Every
/// action of the operation is rendered as labeled lines: no raw JSON and no
/// clipped content.
fn format_output_projector_lines(response: &OperationValue) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    if let Some(error) = response.get("error").and_then(OperationValue::as_str) {
        lines.push(format!("Error: {error}"));
        return lines;
    }
    match response["action"].as_str().unwrap_or("") {
        "targets" => {
            let displays = response["displays"].as_array().map_or(0, Vec::len);
            let sources = response["sources"].as_array().map_or(0, Vec::len);
            lines.push(format!(
                "Targets: {displays} display(s)  ·  {sources} source(s)"
            ));
            let catalog = response["scene_catalog"].as_str().unwrap_or("absent");
            lines.push(format!("Scene catalog: {catalog}"));
            if let Some(list) = response["displays"].as_array() {
                for display in list {
                    let index = display["index"].as_i64().unwrap_or(0);
                    let id = display["id"].as_str().unwrap_or("—");
                    let name = display["name"].as_str().unwrap_or("—");
                    let width = display["width"].as_i64().unwrap_or(0);
                    let height = display["height"].as_i64().unwrap_or(0);
                    let x = display["x"].as_i64().unwrap_or(0);
                    let y = display["y"].as_i64().unwrap_or(0);
                    let primary = if display["primary"].as_bool().unwrap_or(false) {
                        "  ·  primary"
                    } else {
                        ""
                    };
                    lines.push(format!(
                        "Display {index}: {name}  ·  {id}  ·  {width}x{height} at {x},{y}{primary}"
                    ));
                }
            }
            if let Some(list) = response["sources"].as_array() {
                for source in list {
                    if let Some(source) = source.as_str() {
                        lines.push(format!("Source: {source}"));
                    }
                }
            }
        }
        "open" => {
            let active = response["active_projectors"].as_u64().unwrap_or(0);
            let saved = response["saved_layouts"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Opened a projector  ·  {active} active  ·  {saved} saved layout(s)"
            ));
            if response["projector"].is_object() {
                lines.extend(format_output_projector_session_lines(
                    "Opened",
                    &response["projector"],
                ));
            }
            if response.get("window").is_some() {
                lines.extend(format_output_projector_window_lines(
                    &response["window"],
                ));
            }
        }
        "render_frame" => {
            let width = response["width"].as_u64().unwrap_or(0);
            let height = response["height"].as_u64().unwrap_or(0);
            let format = response["format"].as_str().unwrap_or("—");
            let bytes = response["bytes"].as_u64().unwrap_or(0);
            let frames = response["frames"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Rendered: {width}x{height} {format}  ·  {}  ·  frame {frames}",
                format_bytes_human(bytes)
            ));
            lines.push(format!(
                "Projector: {}",
                response["projector"].as_str().unwrap_or("—")
            ));
            lines.push(format!(
                "Source: {}",
                response["source"].as_str().unwrap_or("—")
            ));
            lines.push(format!(
                "Input: {}",
                response["input"].as_str().unwrap_or("—")
            ));
            lines.push(format!(
                "Output: {}",
                response["output"].as_str().unwrap_or("—")
            ));
            let framing = &response["framing"];
            let mode = framing["mode"].as_str().unwrap_or("—");
            let top = framing["top"].as_u64().unwrap_or(0);
            let bottom = framing["bottom"].as_u64().unwrap_or(0);
            let left = framing["left"].as_u64().unwrap_or(0);
            let right = framing["right"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Framing: {mode}  ·  top {top}  ·  bottom {bottom}  ·  left {left}  ·  right {right}"
            ));
            lines.push(format!(
                "Safe guides: {}",
                if response["safe_guides"].as_bool().unwrap_or(false) {
                    "on"
                } else {
                    "off"
                }
            ));
            let badge = response["badge"].as_str().unwrap_or("");
            lines.push(format!(
                "Badge: {}",
                if badge.is_empty() {
                    "none".to_owned()
                } else {
                    badge.to_owned()
                }
            ));
            if response.get("window").is_some() {
                lines.extend(format_output_projector_window_lines(
                    &response["window"],
                ));
            }
        }
        "configure" => {
            let written = response["saved"].as_array().map_or(0, Vec::len);
            lines.push(format!("Configured: {written} setting(s) saved"));
            if let Some(entries) = response["settings"].as_object() {
                for (field, value) in entries {
                    lines.push(format!(
                        "Setting: {field} = {}",
                        output_projector_value_text(value)
                    ));
                }
            }
            if let Some(list) = response["saved"].as_array() {
                for key in list {
                    if let Some(key) = key.as_str() {
                        lines.push(format!("Saved key: {key}"));
                    }
                }
            }
            lines.extend(format_output_projector_settings_lines(
                &response["defaults"],
            ));
        }
        "close" => {
            let active = response["active_projectors"].as_u64().unwrap_or(0);
            let saved = response["saved_layouts"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Closed a projector  ·  {active} active  ·  {saved} saved layout(s)"
            ));
            if response["closed"].is_object() {
                lines.extend(format_output_projector_session_lines(
                    "Closed",
                    &response["closed"],
                ));
            }
        }
        "close_all" => {
            let closed = response["closed_count"].as_u64().unwrap_or(0);
            let active = response["active_projectors"].as_u64().unwrap_or(0);
            let saved = response["saved_layouts"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Closed {closed} projector(s)  ·  {active} active  ·  {saved} saved layout(s)"
            ));
            if let Some(list) = response["closed"].as_array() {
                for id in list {
                    if let Some(id) = id.as_str() {
                        lines.push(format!("Closed: {id}"));
                    }
                }
            }
        }
        "status" => {
            let active = response["active_count"].as_u64().unwrap_or(0);
            let saved = response["saved_layout_count"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Status: {active} active projector(s)  ·  {saved} saved layout(s)"
            ));
            if let Some(list) = response["projectors"].as_array() {
                for session in list {
                    lines.extend(format_output_projector_session_lines("Active", session));
                }
            }
            if let Some(list) = response["saved_layouts"].as_array() {
                for session in list {
                    lines.extend(format_output_projector_session_lines(
                        "Saved layout",
                        session,
                    ));
                }
            }
            lines.extend(format_output_projector_settings_lines(
                &response["settings"],
            ));
        }
        _ => {
            lines.push(format!(
                "Output projector response  ·  action: {}",
                response["action"].as_str().unwrap_or("none")
            ));
            if let Some(entries) = response.as_object() {
                for (field, value) in entries {
                    if field == "action" {
                        continue;
                    }
                    lines.push(format!(
                        "Field: {field} = {}",
                        output_projector_value_text(value)
                    ));
                }
            }
        }
    }
    lines
}

fn format_cd_rip_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    match response["action"].as_str().unwrap_or("") {
        "status" => {
            if let Some(formats) = response["output_formats"].as_array() {
                let summary = formats
                    .iter()
                    .filter_map(OperationValue::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                push_wrapped(&mut lines, format!("Output formats: {summary}"));
            }
            let summary = format!(
                "{}  ·  {}  ·  {} Hz / {} ch  ·  tags {}  ·  track sheet {}  ·  {} ({}x verify, {} rereads, jitter {}, block {} / transfer {} frames)",
                response["output_format"].as_str().unwrap_or("flac"),
                response["name_template"].as_str().unwrap_or(""),
                response["sample_rate"].as_u64().unwrap_or(0),
                response["channels"].as_u64().unwrap_or(0),
                if response["write_tags"].as_bool().unwrap_or(false) { "on" } else { "off" },
                if response["write_track_sheet"].as_bool().unwrap_or(false) { "on" } else { "off" },
                response["extraction_mode"].as_str().unwrap_or("secure"),
                response["verify_reads"].as_u64().unwrap_or(2),
                response["max_rereads"].as_u64().unwrap_or(8),
                if response["jitter_correction"].as_bool().unwrap_or(true) { "on" } else { "off" },
                response["block_frames"].as_u64().unwrap_or(75),
                response["transfer_frames"].as_u64().unwrap_or(26),
            );
            push_wrapped(&mut lines, summary);
            let layout = response["library_layout"].as_str().unwrap_or("");
            push_wrapped(&mut lines, format!("Library layout: {layout}"));
        }
        "drives" => {
            let drives = response["drives"].as_array().cloned().unwrap_or_default();
            if drives.is_empty() {
                push_wrapped(&mut lines, "No optical drives found");
            } else {
                push_wrapped(&mut lines, format!("{} optical drive(s):", drives.len()));
                for drive in &drives {
                    push_wrapped(
                        &mut lines,
                        format!("  {}", drive["path"].as_str().unwrap_or("—")),
                    );
                }
            }
        }
        "inspect" => {
            let summary = format!(
                "{}  ·  {}  ·  {} track(s)  ·  {}",
                response["album"].as_str().unwrap_or("—"),
                response["artist"].as_str().unwrap_or("—"),
                response["tracks"].as_array().map_or(0, Vec::len),
                format_duration_ms(response["duration_ms"].as_u64().unwrap_or(0)),
            );
            push_wrapped(&mut lines, summary);
            let source = response["source"].as_str().unwrap_or("");
            let kind = response["source_kind"].as_str().unwrap_or("");
            push_wrapped(&mut lines, format!("Source: {source}  ·  {kind}"));
            let cd_text = &response["cd_text"];
            if cd_text["present"].as_bool().unwrap_or(false) {
                push_wrapped(
                    &mut lines,
                    format!(
                        "CD-TEXT: {} pack(s)  ·  {}",
                        cd_text["pack_count"].as_u64().unwrap_or(0),
                        cd_text["convention"].as_str().unwrap_or("mmc"),
                    ),
                );
            } else {
                let reason = cd_text["reason"].as_str().unwrap_or("the disc carries none");
                push_wrapped(&mut lines, format!("CD-TEXT: none  ·  {reason}"));
            }
            if let Some(tracks) = response["tracks"].as_array() {
                for track in tracks {
                    let number = track["number"].as_u64().unwrap_or(0);
                    let title = track["title"].as_str().unwrap_or("");
                    let performer = track["performer"].as_str().unwrap_or("");
                    let start = track["start_msf"].as_str().unwrap_or("");
                    let end = track["end_msf"].as_str().unwrap_or("");
                    push_wrapped(
                        &mut lines,
                        format!("Track {number}: {title}  ·  {performer}  ·  {start}-{end}"),
                    );
                }
            }
        }
        "cdtext" => {
            let cd_text = &response["cd_text"];
            if !cd_text["present"].as_bool().unwrap_or(false) {
                let reason = cd_text["reason"].as_str().unwrap_or("the disc carries none");
                push_wrapped(&mut lines, format!("No CD-TEXT  ·  {reason}"));
                return lines;
            }
            let summary = format!(
                "{} pack(s)  ·  {}  ·  tracks {}-{}",
                cd_text["pack_count"].as_u64().unwrap_or(0),
                cd_text["convention"].as_str().unwrap_or("mmc"),
                cd_text["first_track"].as_u64().unwrap_or(0),
                cd_text["last_track"].as_u64().unwrap_or(0),
            );
            push_wrapped(&mut lines, summary);
            if let Some(packs) = cd_text["packs"].as_array() {
                for pack in packs {
                    let kind = pack["kind"].as_str().unwrap_or("");
                    let track = pack["track"].as_u64().unwrap_or(0);
                    let text = pack["text"].as_str().unwrap_or("");
                    let valid = pack["checkword_valid"].as_bool().unwrap_or(false);
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Pack {kind}  ·  track {track}  ·  {}",
                            if valid { text.to_owned() } else { format!("{text} (bad checkword)") }
                        ),
                    );
                }
            }
        }
        "rip" => {
            let rip_status = response["status"].as_str().unwrap_or("completed");
            let failed = response["failed"].as_u64().unwrap_or(0);
            let summary = format!(
                "{}  ·  {}  ·  {} ({} written, {} failed)  ·  {} as {}",
                response["album"].as_str().unwrap_or("—"),
                response["artist"].as_str().unwrap_or("—"),
                rip_status,
                response["written"].as_u64().unwrap_or(0),
                failed,
                format_byte_count(response["bytes"].as_u64().unwrap_or(0)),
                response["output_format"].as_str().unwrap_or("flac"),
            );
            push_wrapped(&mut lines, summary);
            push_wrapped(
                &mut lines,
                format!("Library folder: {}", response["output_dir"].as_str().unwrap_or("")),
            );
            if let Some(sec) = response.get("secure_extraction").and_then(|v| v.as_object()) {
                let requested = sec.get("transfer_frames").and_then(OperationValue::as_u64);
                let effective = sec
                    .get("effective_transfer_frames")
                    .and_then(OperationValue::as_u64);
                if let (Some(req), Some(eff)) = (requested, effective) {
                    if eff < req {
                        let reductions = sec
                            .get("constraint_reductions")
                            .and_then(OperationValue::as_u64)
                            .unwrap_or(0);
                        push_wrapped(
                            &mut lines,
                            format!(
                                "Drive transfer size: requested {req} frames, driver limited to {eff} frames ({reductions} adjustment(s))"
                            ),
                        );
                    }
                }
            }
            if let Some(tracks) = response["tracks"].as_array() {
                for track in tracks {
                    let number = track["number"].as_u64().unwrap_or(0);
                    let title = track["title"].as_str().unwrap_or("");
                    let track_status = track["status"].as_str().unwrap_or("completed");
                    if track_status == "failed" {
                        let reason = track["error"].as_str().unwrap_or("read failed");
                        push_wrapped(
                            &mut lines,
                            format!("Track {number}: {title}  ·  FAILED: {reason}"),
                        );
                    } else {
                        let output = track["output"].as_str().unwrap_or("");
                        let secure_note = track.get("secure").and_then(|s| s.as_object()).map(|s| {
                            let mode = s.get("mode").and_then(OperationValue::as_str).unwrap_or("secure");
                            let verified = s.get("verified").and_then(OperationValue::as_bool).unwrap_or(false);
                            let verification = if verified { "verified" } else { "unverified" };
                            let rereads = s.get("rereads").and_then(OperationValue::as_u64).unwrap_or(0);
                            let jitter = s.get("jitter_corrections").and_then(OperationValue::as_u64).unwrap_or(0);
                            format!("  ·  {mode} ({verification}), rereads {rereads}, jitter {jitter}")
                        }).unwrap_or_default();
                        push_wrapped(
                            &mut lines,
                            format!(
                                "Track {number}: {title}  ·  {}{secure_note}",
                                format_byte_count(track["bytes"].as_u64().unwrap_or(0))
                            ),
                        );
                        push_wrapped(&mut lines, format!("  {output}"));
                    }
                }
            }
            if let Some(sheet) = response["track_sheet"].as_str().filter(|s| !s.is_empty()) {
                let status = response["track_sheet_status"].as_str().unwrap_or("written");
                push_wrapped(&mut lines, format!("Track sheet ({status}): {sheet}"));
            } else if let Some(err) = response["track_sheet_error"].as_str().filter(|s| !s.is_empty()) {
                let status = response["track_sheet_status"].as_str().unwrap_or("failed");
                push_wrapped(&mut lines, format!("Track sheet ({status}): {err}"));
            }
        }
        _ => {}
    }
    lines
}

fn format_audio_track_splitter_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    match response["action"].as_str().unwrap_or("") {
        "analyze" => {
            if let Some(input) = response["input"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Analyzed: {input}"));
            }
            let summary = format!(
                "{}  ·  {} track(s)  ·  {:.1}s  ·  {} Hz / {} ch / {} bit",
                response["format"].as_str().unwrap_or("audio"),
                response["track_count"].as_u64().unwrap_or(0),
                response["duration_seconds"].as_f64().unwrap_or(0.0),
                response["sample_rate"].as_u64().unwrap_or(0),
                response["channels"].as_u64().unwrap_or(0),
                response["bit_depth"].as_u64().unwrap_or(0),
            );
            push_wrapped(&mut lines, summary);
            if let Some(tracks) = response["tracks"].as_array() {
                for track in tracks {
                    let index = track["index"].as_u64().unwrap_or(0);
                    let start = track["start_seconds"].as_f64().unwrap_or(0.0);
                    let end = track["end_seconds"].as_f64().unwrap_or(0.0);
                    let boundary = track["end_boundary"].as_str().unwrap_or("");
                    push_wrapped(
                        &mut lines,
                        format!("Track {index}: {start:.1}s - {end:.1}s  ·  cut at {boundary}"),
                    );
                }
            }
        }
        "split" => {
            if let Some(input) = response["input"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Split: {input}"));
            }
            let summary = format!(
                "{} track(s) written as {}",
                response["track_count"].as_u64().unwrap_or(0),
                response["output_format"].as_str().unwrap_or("source"),
            );
            push_wrapped(&mut lines, summary);
            if let Some(files) = response["files"].as_array() {
                for file in files {
                    let index = file["index"].as_u64().unwrap_or(0);
                    let name = file["file_name"].as_str().unwrap_or("");
                    let duration = file["duration_seconds"].as_f64().unwrap_or(0.0);
                    push_wrapped(
                        &mut lines,
                        format!("Track {index}: {name}  ·  {duration:.1}s"),
                    );
                }
            }
            if let Some(sheet) = response["track_sheet"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Track sheet: {sheet}"));
            }
        }
        "tag" => {
            if let Some(input) = response["input"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Retagged: {input}"));
            }
            if response["tagged"].as_bool().unwrap_or(false) {
                let output = response["output"].as_str().unwrap_or("the input");
                let fields = response["fields_written"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!("{}  ·  {fields} field(s) written", output),
                );
            } else if let Some(note) = response["note"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, note.to_owned());
            }
        }
        "status" => {
            if let Some(formats) = response["output_formats"].as_array() {
                let summary = formats
                    .iter()
                    .filter_map(OperationValue::as_str)
                    .collect::<Vec<_>>()
                    .join(", ");
                push_wrapped(&mut lines, format!("Output formats: {summary}"));
            }
            if let Some(defaults) = response["defaults"].as_object() {
                let summary = defaults
                    .iter()
                    .map(|(key, value)| {
                        let text = if let Some(text) = value.as_str() {
                            text.to_owned()
                        } else if let Some(flag) = value.as_bool() {
                            flag.to_string()
                        } else if let Some(number) = value.as_f64() {
                            format!("{number}")
                        } else {
                            value.to_string()
                        };
                        format!("{key}: {text}")
                    })
                    .collect::<Vec<_>>()
                    .join("  ·  ");
                push_wrapped(&mut lines, format!("Defaults: {summary}"));
            }
            if let Some(registry) = response["format_registry"].as_array() {
                let summary = registry
                    .iter()
                    .filter_map(|entry| entry["format"].as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                push_wrapped(&mut lines, format!("Codec formats: {summary}"));
            }
        }
        _ => {}
    }
    lines
}

/// The lines the Premiere ingest panel shows after a run.
fn format_premiere_ingest_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    match response["action"].as_str().unwrap_or("") {
        "status" => {
            let codecs = response["codecs"].as_array().map_or(0, Vec::len);
            let presets = response["presets"].as_array().map_or(0, Vec::len);
            push_wrapped(
                &mut lines,
                format!("Premiere ingest: {codecs} codec(s)  ·  {presets} preset(s)"),
            );
            let mode = response["resource_mode"].as_str().unwrap_or("standard");
            let workers = response["workers"].as_u64().unwrap_or(0);
            let mkv_limit = if response["mkv_metadata_limit_lifted"]
                .as_bool()
                .unwrap_or(false)
            {
                "uncapped".to_owned()
            } else {
                format!(
                    "{} bytes",
                    response["mkv_metadata_limit_bytes"].as_u64().unwrap_or(0)
                )
            };
            push_wrapped(
                &mut lines,
                format!("Resource mode: {mode}  ·  {workers} worker(s)  ·  MKV metadata: {mkv_limit}"),
            );
            if let Some(note) = response["note"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, note.to_owned());
            }
        }
        "analyze" => {
            let input = response["input"].as_str().unwrap_or("");
            push_wrapped(&mut lines, format!("Analyzed: {input}"));
            let rate = if response["variable_frame_rate"].as_bool().unwrap_or(false) {
                "variable frame rate"
            } else {
                "constant frame rate"
            };
            push_wrapped(
                &mut lines,
                format!(
                    "{}  ·  {}x{}  ·  {} frames",
                    response["container"].as_str().unwrap_or(""),
                    response["width"].as_u64().unwrap_or(0),
                    response["height"].as_u64().unwrap_or(0),
                    response["frames"].as_u64().unwrap_or(0),
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "{}  ·  {}  ·  {:.1}s",
                    rate,
                    response["nominal_frame_rate"].as_str().unwrap_or(""),
                    response["duration_ms"].as_u64().unwrap_or(0) as f64 / 1000.0,
                ),
            );
        }
        "plan" => {
            let input = response["input"].as_str().unwrap_or("");
            push_wrapped(&mut lines, format!("Planned: {input}"));
            push_wrapped(
                &mut lines,
                format!(
                    "{}  ·  {} output frames  ·  {} dropped  ·  {} duplicated",
                    response["frame_rate"].as_str().unwrap_or(""),
                    response["output_frames"].as_u64().unwrap_or(0),
                    response["dropped_frames"].as_u64().unwrap_or(0),
                    response["duplicated_frames"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(note) = response["note"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, note.to_owned());
            }
        }
        "render" | "proxy" => {
            let output = response["output"].as_str().unwrap_or("");
            let label = if response["action"].as_str() == Some("proxy") {
                "Proxy"
            } else {
                "Rendered"
            };
            push_wrapped(&mut lines, format!("{label}: {output}"));
            push_wrapped(
                &mut lines,
                format!(
                    "{}  ·  {}x{}  ·  {}  ·  {} frames",
                    response["codec_label"].as_str().unwrap_or(""),
                    response["width"].as_u64().unwrap_or(0),
                    response["height"].as_u64().unwrap_or(0),
                    response["frame_rate"].as_str().unwrap_or(""),
                    response["output_frames"].as_u64().unwrap_or(0),
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "{:.1}s  ·  {} kbps  ·  {} bit  ·  {} bytes",
                    response["duration_ms"].as_u64().unwrap_or(0) as f64 / 1000.0,
                    response["bitrate_kbps"].as_u64().unwrap_or(0),
                    response["bit_depth"].as_u64().unwrap_or(0),
                    response["bytes"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(path) = response["proxy"]["output"].as_str() {
                push_wrapped(&mut lines, format!("Linked proxy · {path}"));
            }
            if let Some(directory) = response["stems"]["output_dir"].as_str() {
                let count = response["stems"]["files"].as_array().map_or(0, Vec::len);
                push_wrapped(&mut lines, format!("{count} WAV files · {directory}"));
            }
            if response["action"].as_str() == Some("proxy") {
                push_wrapped(
                    &mut lines,
                    format!("Scale: {}", response["proxy_scale"].as_str().unwrap_or("")),
                );
            }
        }
        "split" => {
            let input = response["input"].as_str().unwrap_or("");
            push_wrapped(&mut lines, format!("Split: {input}"));
            let files = response["files"].as_array().map_or(0, Vec::len);
            push_wrapped(
                &mut lines,
                format!(
                    "{}  ·  {} track(s)  ·  {} file(s)",
                    response["layout"].as_str().unwrap_or(""),
                    response["tracks"].as_u64().unwrap_or(0),
                    files,
                ),
            );
            if let Some(list) = response["files"].as_array() {
                for file in list {
                    let name = file["file"].as_str().unwrap_or("");
                    let channels = file["channels"].as_u64().unwrap_or(0);
                    push_wrapped(&mut lines, format!("  {name}  ·  {channels} channel(s)"));
                }
            }
        }
        _ => {}
    }
    lines
}

/// A float as a short number: two places, trailing zeros removed.
fn short_num(value: OperationValue) -> String {
    match value.as_f64() {
        Some(number) => {
            let text = format!("{number:.2}");
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        }
        None => value.as_str().unwrap_or("?").to_owned(),
    }
}

/// One line describing a recipe in words.
fn format_recipe(recipe: &serde_json::Map<String, OperationValue>) -> String {
    format!(
        "Recipe: block {}  ·  denoise {} / {} / {}  ·  deband {}  ·  sharpen {}  ·  grain {}  ·  resampler {}  ·  fields {}",
        recipe["block"].as_u64().unwrap_or(0),
        short_num(recipe["denoise_luma"].clone()),
        short_num(recipe["denoise_chroma"].clone()),
        short_num(recipe["denoise_temporal"].clone()),
        short_num(recipe["deband"].clone()),
        short_num(recipe["sharpen"].clone()),
        if recipe["grain_preserved"].as_bool().unwrap_or(false) {
            "preserved"
        } else {
            "cleaned"
        },
        recipe["resampler"].as_str().unwrap_or("?"),
        recipe["field_policy"].as_str().unwrap_or("?"),
    )
}

/// The AI line of an answer: what the peer did for this work, or what the
/// registry offers when no work was asked of it.
fn ai_note(response: &OperationValue) -> Option<String> {
    let ai = response["ai"].as_object()?;
    if ai.get("asked").is_some() {
        if ai["asked"].as_bool().unwrap_or(false) {
            if ai["advised"].as_bool().unwrap_or(false) {
                let provider = ai["provider"].as_str().unwrap_or("a configured peer");
                let applied: Vec<String> = ai["applied"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(|entry| {
                        Some(format!(
                            "{}={}",
                            entry["name"].as_str()?,
                            entry["value"].as_f64()?
                        ))
                    })
                    .collect();
                return Some(format!(
                    "AI: {provider} refined the recipe ({})",
                    applied.join(", ")
                ));
            }
            if let Some(refused) = ai["refused"].as_str() {
                return Some(format!("AI: the peer's proposal was refused: {refused}"));
            }
            return Some(
                "AI: the peer had nothing to add; the deterministic recipe stands".to_owned(),
            );
        }
        return Some("AI: off — the deterministic recipe is in charge".to_owned());
    }
    if ai["vision_ready"].as_bool().unwrap_or(false) {
        let provider = ai["provider"].as_str().unwrap_or("a configured peer");
        return Some(format!("AI: {provider} is ready to advise"));
    }
    let note = ai["note"].as_str().unwrap_or("no peer configured");
    Some(format!("AI: {note}"))
}

fn format_layout_scaling_display_lines(
    lines: &mut Vec<String>,
    label_prefix: &str,
    entry: &OperationValue,
) {
    if let Some(summary) = entry["summary"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(lines, format!("{label_prefix}: {summary}"));
    }
    let lw = entry["logical_width"].as_u64().unwrap_or(0);
    let lh = entry["logical_height"].as_u64().unwrap_or(0);
    let pw = entry["physical_width"].as_u64().unwrap_or(0);
    let ph = entry["physical_height"].as_u64().unwrap_or(0);
    let res = entry["resolution"].as_str().unwrap_or("—");
    let dpi = entry["dpi"].as_f64().unwrap_or(96.0);
    let pct = entry["display_percent"].as_f64().unwrap_or(100.0);
    let active_scale = entry["layout_scale"].as_f64().unwrap_or(1.0);
    let derived_scale = entry["derived_scale"].as_f64().unwrap_or(active_scale);
    let mut flags = Vec::new();
    if entry["pinned"].as_bool().unwrap_or(false) {
        flags.push("pinned");
    }
    if entry["clamped"].as_bool().unwrap_or(false) {
        flags.push("clamped");
    }
    if entry["defaulted"].as_bool().unwrap_or(false) {
        flags.push("defaulted");
    }
    let flag_suffix = if flags.is_empty() {
        String::new()
    } else {
        format!("  ·  Flags: {}", flags.join(", "))
    };
    let screen_suffix = match (
        entry.get("screen_width").and_then(OperationValue::as_u64),
        entry.get("screen_height").and_then(OperationValue::as_u64),
    ) {
        (Some(sw), Some(sh)) => format!("  ·  Monitor: {sw}x{sh}"),
        _ => String::new(),
    };
    push_wrapped(
        lines,
        format!(
            "Geometry: {lw}x{lh} logical -> {pw}x{ph} physical ({res}){screen_suffix}  ·  DPI: {dpi:.1} ({pct:.0}%)  ·  Scale: {active_scale:.2} (derived {derived_scale:.2}){flag_suffix}"
        ),
    );
    if let Some(m) = entry.get("metrics").filter(|v| v.is_object()) {
        push_wrapped(
            lines,
            format!(
                "Metrics (px): margin {}  ·  gutter {}  ·  padding {}  ·  row {}  ·  control {}/{}  ·  min target {}  ·  focus ring {}",
                m["margin"].as_i64().unwrap_or(0),
                m["gutter"].as_i64().unwrap_or(0),
                m["padding"].as_i64().unwrap_or(0),
                m["row_height"].as_i64().unwrap_or(0),
                m["control_height"].as_i64().unwrap_or(0),
                m["control_height_large"].as_i64().unwrap_or(0),
                m["min_target"].as_i64().unwrap_or(0),
                m["focus_ring"].as_i64().unwrap_or(0),
            ),
        );
    }
    if let Some(ts) = entry.get("type_scale").filter(|v| v.is_object()) {
        push_wrapped(
            lines,
            format!(
                "Typography (px): title {}  ·  section {}  ·  body {}  ·  caption {}  ·  badge {}",
                ts["page_title"].as_i64().unwrap_or(0),
                ts["section"].as_i64().unwrap_or(0),
                ts["body"].as_i64().unwrap_or(0),
                ts["caption"].as_i64().unwrap_or(0),
                ts["badge"].as_i64().unwrap_or(0),
            ),
        );
    }
}

fn format_layout_scaling_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("profile");
    let focus = &response["focus"];

    match action {
        "restore_default_scale" => {
            let summary = response["summary"]
                .as_str()
                .or_else(|| response.pointer("/restored/summary").and_then(OperationValue::as_str))
                .unwrap_or("1200x750 at 100%");
            push_wrapped(&mut lines, format!("Default scale restored  ·  {summary}"));
            if let Some(restored) = response.get("restored").filter(|v| v.is_object()) {
                format_layout_scaling_display_lines(&mut lines, "Restored profile", restored);
            }
        }
        "fit_window_to_screen" => {
            if let Some(fitted) = response.get("fitted").filter(|v| v.is_object()) {
                let w = fitted["width"].as_u64().unwrap_or(0);
                let h = fitted["height"].as_u64().unwrap_or(0);
                let sw = fitted["screen_width"].as_u64().unwrap_or(0);
                let sh = fitted["screen_height"].as_u64().unwrap_or(0);
                let margin = fitted["margin"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!("Fit window to screen  ·  Fitted: {w}x{h} in {sw}x{sh} (margin {margin} px)"),
                );
                let lw = fitted["logical_width"].as_u64().unwrap_or(0);
                let lh = fitted["logical_height"].as_u64().unwrap_or(0);
                let pw = fitted["physical_width"].as_u64().unwrap_or(0);
                let ph = fitted["physical_height"].as_u64().unwrap_or(0);
                let shrink = fitted["shrink"].as_f64().unwrap_or(1.0);
                let scale = fitted["layout_scale"].as_f64().unwrap_or(1.0);
                push_wrapped(
                    &mut lines,
                    format!(
                        "Window: {lw}x{lh} logical -> {pw}x{ph} physical  ·  Scale: {scale:.2}  ·  Shrink factor: {shrink:.3}"
                    ),
                );
                let state = fitted.pointer("/container/state").and_then(OperationValue::as_str).unwrap_or("fits");
                if state == "overflow" {
                    let ox = fitted.pointer("/container/overflow_x").and_then(OperationValue::as_f64).unwrap_or(0.0);
                    let oy = fitted.pointer("/container/overflow_y").and_then(OperationValue::as_f64).unwrap_or(0.0);
                    push_wrapped(
                        &mut lines,
                        format!("Fit state: Overflow ({ox:.0} px horizontal, {oy:.0} px vertical)"),
                    );
                } else {
                    lines.push("Fit state: Fits within available screen region".to_owned());
                }
                if let Some(ring) = fitted.get("focus_ring").filter(|v| v.is_object()) {
                    let inside = if fitted["focus_ring_inside_screen"].as_bool().unwrap_or(false) {
                        "yes"
                    } else {
                        "no"
                    };
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Focus ring: ({}, {}) {}x{} px  ·  Inside screen: {inside}",
                            ring["x"].as_i64().unwrap_or(0),
                            ring["y"].as_i64().unwrap_or(0),
                            ring["width"].as_i64().unwrap_or(0),
                            ring["height"].as_i64().unwrap_or(0),
                        ),
                    );
                }
            }
        }
        "focus_order" => {
            let count = focus["count"].as_u64().unwrap_or(0);
            let complete = if focus["traversal_complete"].as_bool().unwrap_or(false) {
                "complete"
            } else {
                "incomplete"
            };
            push_wrapped(
                &mut lines,
                format!("Keyboard focus order  ·  {count} control(s)  ·  Traversal: {complete}"),
            );
            if let Some(order) = focus["order"].as_array().filter(|o| !o.is_empty()) {
                let labels = order
                    .iter()
                    .filter_map(OperationValue::as_str)
                    .map(|id| id.rsplit('.').next().unwrap_or(id).replace('_', " "))
                    .collect::<Vec<_>>()
                    .join("  ->  ");
                push_wrapped(&mut lines, format!("Controls: {labels}"));
            }
            let opened = focus["opened_with"]
                .as_u64()
                .map(|n| n.to_string())
                .unwrap_or_else(|| "none".to_owned());
            let keys_len = focus["key_outcomes"].as_array().map_or(0, Vec::len);
            push_wrapped(
                &mut lines,
                format!("Opening focus: index {opened}  ·  Key outcomes checked: {keys_len}"),
            );
            let stays = if focus["disabled_stays_in_order"].as_bool().unwrap_or(false) { "yes" } else { "no" };
            let skipped = if focus["disabled_skipped"].as_bool().unwrap_or(false) { "yes" } else { "no" };
            let refused = if focus["disabled_focus_refused"].as_bool().unwrap_or(false) { "yes" } else { "no" };
            push_wrapped(
                &mut lines,
                format!("Disabled control policy: stays in order ({stays})  ·  skipped ({skipped})  ·  focus refused ({refused})"),
            );
            return lines;
        }
        _ => {
            let displays = response["displays"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let automatic = response
                .pointer("/scale_preference/automatic")
                .and_then(OperationValue::as_bool)
                .unwrap_or(true);
            let requested = response
                .pointer("/scale_preference/requested")
                .and_then(OperationValue::as_str)
                .unwrap_or("auto");
            let mode_label = if automatic {
                format!("Automatic ({requested})")
            } else {
                format!("Pinned ({requested})")
            };
            push_wrapped(
                &mut lines,
                format!(
                    "Display scale profile  ·  Scale mode: {mode_label}  ·  {} display(s)",
                    displays.len()
                ),
            );
            for (idx, entry) in displays.iter().enumerate() {
                format_layout_scaling_display_lines(&mut lines, &format!("Display {}", idx + 1), entry);
            }
        }
    }

    if focus.is_object() {
        let count = focus["count"].as_u64().unwrap_or(0);
        let complete = if focus["traversal_complete"].as_bool().unwrap_or(false) {
            "complete"
        } else {
            "incomplete"
        };
        let opened = focus["opened_with"]
            .as_u64()
            .map(|n| n.to_string())
            .unwrap_or_else(|| "none".to_owned());
        push_wrapped(
            &mut lines,
            format!("Focus navigation: {count} control(s)  ·  Opens at index {opened}  ·  Traversal: {complete}"),
        );
    }
    lines
}

fn format_vhs_calibration_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let w = response["width"].as_u64().unwrap_or(0);
    let h = response["height"].as_u64().unwrap_or(0);
    let count = response["pictures"].as_u64().unwrap_or(0);
    let fmt = response["format"].as_str().unwrap_or("tape");
    lines.push(format!("Calibrated {w}x{h} · {count} pictures · {fmt}"));
    if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {output}"));
    }
    let border = &response["border"];
    if border["found"].as_bool().unwrap_or(false) {
        lines.push(format!(
            "Head switch: {} top, {} bottom lines (confidence {:.2})",
            border["top_lines"].as_u64().unwrap_or(0),
            border["bottom_lines"].as_u64().unwrap_or(0),
            border["confidence"].as_f64().unwrap_or(0.0),
        ));
    } else {
        lines.push("Head switch: none detected".to_owned());
    }
    let levels = &response["levels"];
    lines.push(format!(
        "Levels: black {:.1} ({:.1} IRE) · white {:.1} ({:.1} IRE) · setup {:.1} IRE",
        levels["black_code"].as_f64().unwrap_or(0.0),
        levels["black_ire"].as_f64().unwrap_or(0.0),
        levels["white_code"].as_f64().unwrap_or(0.0),
        levels["white_ire"].as_f64().unwrap_or(0.0),
        levels["setup_ire"].as_f64().unwrap_or(0.0),
    ));
    let chroma = &response["chroma"];
    lines.push(format!(
        "Chroma: drift {:+.1}/{:+.1} · delay {:+.2} (limit {}) · phase {:+.1} deg",
        chroma["cb_drift"].as_f64().unwrap_or(0.0),
        chroma["cr_drift"].as_f64().unwrap_or(0.0),
        chroma["delay_samples"].as_f64().unwrap_or(0.0),
        chroma["delay_limit"].as_u64().unwrap_or(0),
        chroma["phase_error_deg"].as_f64().unwrap_or(0.0),
    ));
    let verify = &response["verify"];
    lines.push(format!(
        "Verify residuals: drift {:.2} · phase {:.2} deg · black {:.2} code",
        verify["residual_drift"].as_f64().unwrap_or(0.0),
        verify["residual_phase_deg"].as_f64().unwrap_or(0.0),
        verify["residual_black_code"].as_f64().unwrap_or(0.0),
    ));
    if let Some(audio_n) = response["audio_track_count"].as_u64().filter(|&n| n > 0) {
        lines.push(format!("Audio tracks preserved: {audio_n}"));
    }
    lines
}

fn format_alpha_channel_export_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let width = response["width"].as_u64().unwrap_or(0);
    let height = response["height"].as_u64().unwrap_or(0);
    let frames = response["frames"].as_u64().unwrap_or(0);
    let format = response["format"].as_str().unwrap_or("unknown");
    let container = response["container"].as_str().unwrap_or("unknown");
    let alpha = response["alpha"].as_str().unwrap_or("keep");
    lines.push(format!(
        "{width} x {height} · {frames} pictures · {format} in {container}"
    ));
    let written = response["alpha_written"].as_bool().unwrap_or(false);
    let carried = response["source_has_alpha"].as_bool().unwrap_or(false);
    lines.push(if written {
        "Alpha channel written".to_owned()
    } else if carried {
        "Alpha channel discarded".to_owned()
    } else {
        "Source carries no alpha channel".to_owned()
    });
    lines.push(format!("Colour against alpha: {alpha}"));
    if let Some(detected) = response["source_alpha_detected"].as_str() {
        lines.push(format!("Source association: {detected}"));
    }
    if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {output}"));
    }
    lines
}

fn format_webp_sequence_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let width = response["width"].as_u64().unwrap_or(0);
    let height = response["height"].as_u64().unwrap_or(0);
    let written_width = response["written_width"].as_u64().unwrap_or(width);
    let written_height = response["written_height"].as_u64().unwrap_or(height);
    let frames = response["frames"].as_u64().unwrap_or(0);
    let mode = response["mode"].as_str().unwrap_or("unknown");
    let quality = response["quality"].as_u64().unwrap_or(0);
    let fps = response["fps"].as_u64().unwrap_or(0);
    let denominator = response["fps_denominator"].as_u64().unwrap_or(1).max(1);
    let picture = if written_width == width && written_height == height {
        format!("{width} x {height}")
    } else {
        format!("{width} x {height} padded to {written_width} x {written_height}")
    };
    lines.push(format!("{picture} · {frames} pictures · {mode} WebP"));
    let mut details = format!("Rate {fps}/{denominator}");
    if mode == "lossy" {
        details.push_str(&format!(" · quality {quality}"));
    }
    if let Some(threads) = response["encode_threads"].as_u64() {
        details.push_str(&format!(" · encoding threads {threads}"));
    }
    lines.push(details);
    let written = response["alpha_written"].as_bool().unwrap_or(false);
    let carried = response["source_has_alpha"].as_bool().unwrap_or(false);
    lines.push(if written {
        "Alpha channel written".to_owned()
    } else if carried {
        "Alpha channel discarded".to_owned()
    } else {
        "Source carries no alpha channel".to_owned()
    });
    if let Some(files) = response["files"].as_array() {
        match (files.first(), files.last()) {
            (Some(first), Some(last)) => {
                let first = first.as_str().unwrap_or_default();
                let last = last.as_str().unwrap_or_default();
                if first == last {
                    lines.push(format!("File: {first}"));
                } else {
                    lines.push(format!("Files: {first} to {last}"));
                }
            }
            _ => {}
        }
    }
    if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {output}"));
    }
    lines
}

fn format_vhs_restore_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let w = response["width"].as_u64().unwrap_or(0);
    let h = response["height"].as_u64().unwrap_or(0);
    let count = response["frames"].as_u64().unwrap_or(0);
    let order = response["field_order"].as_str().unwrap_or("unknown");
    let deint = response["deinterlace"].as_str().unwrap_or("adaptive");
    lines.push(format!(
        "Restored {w}x{h} · {count} pictures · {order} · deinterlace {deint}"
    ));
    if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {output}"));
    }
    let before = &response["before"];
    let after = &response["after"];
    lines.push(format!(
        "Combing: {:.3} -> {:.3} · Luma noise: {:.3} -> {:.3}",
        before["combing"].as_f64().unwrap_or(0.0),
        after["combing"].as_f64().unwrap_or(0.0),
        before["luma_noise"].as_f64().unwrap_or(0.0),
        after["luma_noise"].as_f64().unwrap_or(0.0),
    ));
    lines.push(format!(
        "Jitter: {:.3} -> {:.3} · Tracking: {:.3} -> {:.3}",
        before["jitter"].as_f64().unwrap_or(0.0),
        after["jitter"].as_f64().unwrap_or(0.0),
        before["tracking_error"].as_f64().unwrap_or(0.0),
        after["tracking_error"].as_f64().unwrap_or(0.0),
    ));
    let audio_count = response["audio_track_count"].as_u64().unwrap_or(0);
    if audio_count == 0
        && before["hum_level"].as_f64().unwrap_or(0.0) == 0.0
        && after["hum_level"].as_f64().unwrap_or(0.0) == 0.0
    {
        lines.push("Audio: none".to_owned());
    } else {
        lines.push(format!(
            "Audio: hum {:.1} -> {:.1} dB · hiss {:.1} -> {:.1} dB · clicks {} -> {}",
            before["hum_level"].as_f64().unwrap_or(0.0),
            after["hum_level"].as_f64().unwrap_or(0.0),
            before["hiss_level"].as_f64().unwrap_or(0.0),
            after["hiss_level"].as_f64().unwrap_or(0.0),
            before["clicks"].as_u64().unwrap_or(0),
            after["clicks"].as_u64().unwrap_or(0),
        ));
    }
    if audio_count > 0 {
        lines.push(format!("Audio tracks preserved: {audio_count}"));
    }
    lines
}

fn format_video_stabilizer_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let w = response["width"].as_u64().unwrap_or(0);
    let h = response["height"].as_u64().unwrap_or(0);
    let count = response["frames"].as_u64().unwrap_or(0);
    let fps_num = response["fps_num"].as_u64().unwrap_or(0);
    let fps_den = response["fps_den"].as_u64().unwrap_or(0);
    let elapsed = response["elapsed_ms"].as_u64().unwrap_or(0);
    let rate = if fps_den == 0 {
        fps_num as f64
    } else {
        fps_num as f64 / fps_den as f64
    };
    lines.push(format!(
        "Stabilised {w}x{h} · {count} pictures · {rate:.3} fps · {elapsed} ms"
    ));
    if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {output}"));
    }
    let motion = &response["motion"];
    lines.push(format!(
        "Motion: {} pairs measured · mean {:.1} px · max {:.1} px",
        motion["pairs_measured"].as_u64().unwrap_or(0),
        motion["mean_shift_px"].as_f64().unwrap_or(0.0),
        motion["max_shift_px"].as_f64().unwrap_or(0.0),
    ));
    let correction = &response["correction"];
    lines.push(format!(
        "Correction: {} frames moved · mean {:.1} px · max {:.1} px",
        correction["applied"].as_u64().unwrap_or(0),
        correction["mean_px"].as_f64().unwrap_or(0.0),
        correction["max_px"].as_f64().unwrap_or(0.0),
    ));
    let mix = &response["estimator_mix"];
    let border = response["border"].as_str().unwrap_or("crop");
    let shutter = if response["rolling_shutter"].as_bool().unwrap_or(false) {
        "on"
    } else {
        "off"
    };
    lines.push(format!(
        "Estimators: {} phase · {} block · border {border} · rolling shutter {shutter}",
        mix["phase"].as_u64().unwrap_or(0),
        mix["block"].as_u64().unwrap_or(0),
    ));
    let audio_tracks = response["audio_tracks"].as_u64().unwrap_or(0);
    if audio_tracks == 0 {
        lines.push("Audio: silent track synthesised".to_owned());
    } else {
        lines.push(format!(
            "Audio: {audio_tracks} track{} preserved",
            if audio_tracks == 1 { "" } else { "s" }
        ));
    }
    lines
}

fn format_intake_action(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("probe");
    let family = response["family"].as_str().unwrap_or("unknown");
    let source = response["source"]
        .as_str()
        .or_else(|| response["source_path"].as_str())
        .unwrap_or("");
    let size = response["size"].as_u64().unwrap_or(0);
    let mut header = format!("Legacy intake: {action}  ·  {family}  ·  {size} bytes");
    if !source.is_empty() {
        header.push_str(&format!("  ·  {source}"));
    }
    push_wrapped(&mut lines, header);
    if let Some(video) = response.get("video").filter(|v| v.is_object()) {
        let codec = video["codec"].as_str().unwrap_or("unknown");
        let label = video["label"].as_str().unwrap_or("");
        let width = video["width"].as_u64().unwrap_or(0);
        let height = video["height"].as_u64().unwrap_or(0);
        let fps = video["fps"].as_str().unwrap_or("");
        let mut line = format!("Video: {codec}");
        if !label.is_empty() {
            line.push_str(&format!(" ({label})"));
        }
        line.push_str(&format!("  ·  {width}x{height}"));
        if !fps.is_empty() {
            line.push_str(&format!("  ·  {fps} fps"));
        }
        if video["interlaced"].as_bool() == Some(true) {
            line.push_str("  ·  interlaced");
        }
        push_wrapped(&mut lines, line);
    }
    if let Some(audio) = response["audio"].as_array().filter(|a| !a.is_empty()) {
        let summary = audio
            .iter()
            .map(|track| {
                let codec = track["codec"].as_str().unwrap_or("unknown");
                let rate = track["sample_rate"].as_u64().unwrap_or(0);
                let channels = track["channels"].as_u64().unwrap_or(0);
                let bits = track["bits"].as_u64().unwrap_or(0);
                format!("{codec} {rate} Hz {channels} ch {bits}-bit")
            })
            .collect::<Vec<_>>()
            .join("  ·  ");
        push_wrapped(&mut lines, format!("Audio: {summary}"));
    }
    if let Some(timecode) = response.get("timecode").filter(|t| t.is_object()) {
        let h = timecode["hours"].as_u64().unwrap_or(0);
        let m = timecode["minutes"].as_u64().unwrap_or(0);
        let s = timecode["seconds"].as_u64().unwrap_or(0);
        let f = timecode["frames"].as_u64().unwrap_or(0);
        let sep = if timecode["drop_frame"].as_bool() == Some(true) {
            ';'
        } else {
            ':'
        };
        push_wrapped(&mut lines, format!("Timecode: {h:02}:{m:02}:{s:02}{sep}{f:02}"));
    }
    let frames = response["frames"].as_u64().unwrap_or(0);
    let duration = response["duration_ms"].as_u64().unwrap_or(0);
    if frames > 0 || duration > 0 {
        let mut line = format!("Timing: {frames} frames");
        if duration > 0 {
            line.push_str(&format!("  ·  {duration} ms"));
        }
        push_wrapped(&mut lines, line);
    }
    let packets = response["packets"].as_u64().unwrap_or(0);
    let video_packets = response["video_packets"].as_u64().unwrap_or(0);
    let audio_packets = response["audio_packets"].as_u64().unwrap_or(0);
    if packets > 0 || video_packets > 0 || audio_packets > 0 {
        push_wrapped(
            &mut lines,
            format!(
                "Packets: {packets} total  ·  {video_packets} video  ·  {audio_packets} audio"
            ),
        );
    }
    if let Some(output) = response["output"].as_str() {
        let container = response["container"].as_str().unwrap_or("");
        let bytes = response["output_bytes"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!("Output: {container}  ·  {bytes} bytes  ·  {output}"),
        );
    }
    if let Some(manifest) = response["manifest"].as_str() {
        let extracted = response["packets"].as_u64().unwrap_or(0);
        let audio_files = response["audio_packets"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!(
                "Demux: {extracted} extracted packets  ·  {audio_files} audio files  ·  {manifest}"
            ),
        );
    }
    if let Some(tv) = response["tv_system"].as_str() {
        push_wrapped(&mut lines, format!("TV system: {tv}"));
    }
    lines
}

fn format_legacy_intake_lines(response: &OperationValue) -> Vec<String> {
    if response["action"].is_string() {
        return format_intake_action(response);
    }
    let mut lines = Vec::new();
    let count = response["sources"].as_u64().unwrap_or(0);
    let mut header = format!(
        "Legacy intake: {count} source{} surveyed",
        if count == 1 { "" } else { "s" }
    );
    if let Some(workers) = response["workers"].as_u64() {
        header.push_str(&format!(
            " · {workers} worker{}",
            if workers == 1 { "" } else { "s" }
        ));
        if let Some(mode) = response["resource_mode"].as_str() {
            header.push_str(&format!(" ({mode})"));
        }
    }
    lines.push(header);
    if let Some(files) = response["files"].as_array() {
        for file in files {
            let path = file["path"].as_str().unwrap_or("?");
            if let Some(err) = file["error"].as_str() {
                push_wrapped(&mut lines, format!("Error ({path}): {err}"));
                continue;
            }
            let survey = &file["survey"];
            let family = survey["family"].as_str().unwrap_or("?");
            let video = &survey["video"];
            let vdesc = if video.is_object() {
                format!(
                    "{} {}x{} {}",
                    video["codec"].as_str().unwrap_or("?"),
                    video["width"].as_u64().unwrap_or(0),
                    video["height"].as_u64().unwrap_or(0),
                    video["fps"].as_str().unwrap_or(""),
                )
            } else {
                "no video".to_owned()
            };
            let audio_n = survey["audio"].as_array().map_or(0, Vec::len);
            let packets = file["demux"]["packets"].as_u64().unwrap_or(0);
            let tc_suffix = if survey["timecode"].is_object() {
                let tc = &survey["timecode"];
                let drop = if tc["drop_frame"].as_bool().unwrap_or(false) {
                    " drop"
                } else {
                    ""
                };
                format!(
                    " · timecode {:02}:{:02}:{:02}:{:02}{drop}",
                    tc["hours"].as_u64().unwrap_or(0),
                    tc["minutes"].as_u64().unwrap_or(0),
                    tc["seconds"].as_u64().unwrap_or(0),
                    tc["frames"].as_u64().unwrap_or(0),
                )
            } else {
                String::new()
            };
            push_wrapped(
                &mut lines,
                format!(
                    "Source ({family}): {vdesc} · {audio_n} audio tracks · {packets} packets{tc_suffix}"
                ),
            );
        }
    }
    lines
}

fn format_radio_podcast_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("status");
    match action {
        "catalog_search" => {
            let total = response["total_matches"].as_u64().unwrap_or(0);
            let shown = response["returned"].as_u64().unwrap_or(0);
            let catalog_total = response["catalog_count"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Station catalog: {total} match(es) ({shown} shown of {catalog_total} stations)"
            ));
            if let Some(arr) = response["stations"].as_array() {
                for st in arr.iter().take(8) {
                    let id = st["id"].as_str().unwrap_or("");
                    let name = st["name"].as_str().unwrap_or("Station");
                    let genre = st["genre"].as_str().unwrap_or("");
                    let br = st["bitrate_kbps"].as_u64().unwrap_or(0);
                    let codec = st["codec"].as_str().unwrap_or("");
                    push_wrapped(
                        &mut lines,
                        format!("{name} [{id}] · {genre} · {codec} {br} kbps"),
                    );
                }
            }
        }
        "catalog_genres" => {
            let total = response["total_stations"].as_u64().unwrap_or(0);
            let genres = response["genres"].as_object().map_or(0, serde_json::Map::len);
            let countries = response["countries"].as_object().map_or(0, serde_json::Map::len);
            lines.push(format!(
                "Station directory: {total} stations across {genres} genres and {countries} countries"
            ));
        }
        "catalog_probe" => {
            let p = &response["probe"];
            let station = p["station"].as_str().unwrap_or("Station");
            let fmt = p["format"].as_str().unwrap_or("mp3");
            let br = p["bitrate_kbps"].as_u64().unwrap_or(0);
            let now_playing = p["current_title"].as_str().unwrap_or("(live)");
            push_wrapped(
                &mut lines,
                format!("Live probe ({station}): {fmt} {br} kbps · {now_playing}"),
            );
        }
        "capture_station" => {
            let rep = &response["report"];
            let station = rep["station"].as_str().unwrap_or("Station");
            let tracks = rep["tracks"].as_array().map_or(0, Vec::len);
            let bytes = rep["total_audio_bytes"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Radio capture ({station}): {tracks} track(s) · {bytes} audio bytes"
            ));
            if let Some(arr) = rep["tracks"].as_array() {
                for t in arr {
                    let artist = t["artist"].as_str().unwrap_or("");
                    let title = t["title"].as_str().unwrap_or("Track");
                    let path = t["path"].as_str().unwrap_or("");
                    push_wrapped(&mut lines, format!("{artist} - {title}: {path}"));
                }
            }
        }
        "capture_parallel" => {
            let count = response["stations_captured"].as_u64().unwrap_or(0);
            let total = response["total_tracks"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Parallel radio capture: {count} station(s) · {total} track(s)"
            ));
        }
        "podcast_probe" => {
            let show = response["show"].as_str().unwrap_or("Podcast");
            let count = response["episode_count"].as_u64().unwrap_or(0);
            lines.push(format!("Podcast feed ({show}): {count} episode(s)"));
        }
        "podcast_download" => {
            let show = response["show"].as_str().unwrap_or("Podcast");
            let count = response["episodes_downloaded"].as_u64().unwrap_or(0);
            lines.push(format!("Podcast download ({show}): {count} episode(s) saved"));
        }
        "scheduler_start" | "scheduler_stop" | "scheduler_status" => {
            let sched = &response["scheduler"];
            let running = if sched["running"].as_bool().unwrap_or(false) {
                "active"
            } else {
                "stopped"
            };
            let poll = sched["poll_interval_ms"].as_u64().unwrap_or(1000);
            let done = sched["unattended_runs_completed"].as_u64().unwrap_or(0);
            let failed = sched["unattended_runs_failed"].as_u64().unwrap_or(0);
            let due = sched["schedules_due"].as_u64().unwrap_or(0);
            lines.push(format!(
                "Unattended scheduler ({running}, poll {poll} ms): {done} completed · {failed} failed · {due} due"
            ));
        }
        _ => {
            let wl = response["wishlist_count"].as_u64().unwrap_or(0);
            let sc = response["schedule_count"].as_u64().unwrap_or(0);
            let https = if response["https_supported"].as_bool().unwrap_or(true) {
                "HTTP+HTTPS"
            } else {
                "HTTP"
            };
            lines.push(format!(
                "Radio & Podcast ({action}, {https}): {wl} wishlist item(s) · {sc} schedule(s)"
            ));
            if let Some(sched) = response.get("scheduler").filter(|v| v.is_object()) {
                let running = if sched["running"].as_bool().unwrap_or(false) {
                    "active"
                } else {
                    "stopped"
                };
                let poll = sched["poll_interval_ms"].as_u64().unwrap_or(1000);
                let done = sched["unattended_runs_completed"].as_u64().unwrap_or(0);
                lines.push(format!(
                    "Unattended scheduler: {running} ({poll} ms) · {done} unattended run(s)"
                ));
            }
        }
    }
    lines
}

fn format_color_scopes_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("measure");
    let workers = response["workers"].as_u64().unwrap_or(1);
    match action {
        "measure" => {
            let width = response["width"].as_u64().unwrap_or(0);
            let height = response["height"].as_u64().unwrap_or(0);
            let frames = response["frames"].as_u64().unwrap_or(1);
            let frame_idx = response["frame"].as_u64().unwrap_or(0);
            let ts_ms = response["timestamp_ms"].as_u64().unwrap_or(0);
            let frame_summary = if frames > 1 {
                format!("{frames} frames, selected #{frame_idx} @ {ts_ms} ms")
            } else {
                format!("{frames} frame")
            };
            push_wrapped(
                &mut lines,
                format!(
                    "Colour scopes  ·  Action: measure  ·  Picture: {width}x{height} ({frame_summary})  ·  Workers: {workers}"
                ),
            );
            if let Some(source) = response["source"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Source: {source}"));
            }
            if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
                let sw = response["scope_width"].as_u64().unwrap_or(0);
                let sh = response["scope_height"].as_u64().unwrap_or(0);
                let sfmt = response["scope_format"].as_str().unwrap_or("png").to_ascii_uppercase();
                push_wrapped(
                    &mut lines,
                    format!("Scope image ({sw}x{sh} {sfmt}): {output}"),
                );
            }
            if let Some(scopes) = response.get("scopes").and_then(OperationValue::as_object) {
                if let Some(parade) = scopes.get("parade").and_then(OperationValue::as_object) {
                    let mut parts = Vec::new();
                    for (label, key) in [("Red", "red"), ("Green", "green"), ("Blue", "blue")] {
                        if let Some(stats) = parade
                            .get(key)
                            .and_then(|c| c.get("statistics"))
                            .and_then(OperationValue::as_object)
                        {
                            let low = stats.get("low").and_then(OperationValue::as_u64).unwrap_or(0);
                            let high = stats.get("high").and_then(OperationValue::as_u64).unwrap_or(0);
                            let mean = stats.get("mean").and_then(OperationValue::as_f64).unwrap_or(0.0);
                            let below = stats.get("below").and_then(OperationValue::as_u64).unwrap_or(0);
                            let above = stats.get("above").and_then(OperationValue::as_u64).unwrap_or(0);
                            parts.push(format!(
                                "{label} {low}..{high} (mean {mean:.1}, out {below}/{above})"
                            ));
                        }
                    }
                    if !parts.is_empty() {
                        push_wrapped(&mut lines, format!("Parade: {}", parts.join("  ·  ")));
                    }
                }
                if let Some(waveform) = scopes.get("waveform").and_then(OperationValue::as_object) {
                    if let Some(stats) = waveform
                        .get("statistics")
                        .and_then(OperationValue::as_object)
                    {
                        let low = stats.get("low").and_then(OperationValue::as_u64).unwrap_or(0);
                        let high = stats.get("high").and_then(OperationValue::as_u64).unwrap_or(0);
                        let mean = stats.get("mean").and_then(OperationValue::as_f64).unwrap_or(0.0);
                        let median = stats.get("median").and_then(OperationValue::as_f64).unwrap_or(0.0);
                        let below = stats.get("below").and_then(OperationValue::as_u64).unwrap_or(0);
                        let above = stats.get("above").and_then(OperationValue::as_u64).unwrap_or(0);
                        let cols = waveform
                            .get("traces")
                            .and_then(OperationValue::as_array)
                            .map_or(0, Vec::len);
                        push_wrapped(
                            &mut lines,
                            format!(
                                "Waveform luma: {low}..{high}  ·  mean {mean:.1}  ·  median {median:.0}  ·  excursions {below} low / {above} high  ·  {cols} columns"
                            ),
                        );
                    }
                }
                if let Some(vec_scope) = scopes.get("vectorscope").and_then(OperationValue::as_object) {
                    let cells = vec_scope.get("cells").and_then(OperationValue::as_u64).unwrap_or(0);
                    let stats = vec_scope.get("statistics");
                    let count = stats.and_then(|s| s["count"].as_u64()).unwrap_or(0);
                    let hue = stats.and_then(|s| s["hue"].as_f64()).unwrap_or(0.0);
                    let chroma = stats.and_then(|s| s["chroma"].as_f64()).unwrap_or(0.0);
                    let peak = stats.and_then(|s| s["peak"].as_f64()).unwrap_or(0.0);
                    let outside = stats.and_then(|s| s["outside"].as_u64()).unwrap_or(0);
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Vectorscope ({cells}x{cells}): {count} samples  ·  hue {hue:.1} deg  ·  chroma {chroma:.3}  ·  peak {peak:.3}  ·  outside {outside}"
                        ),
                    );
                }
                if let Some(hist) = scopes.get("histogram").and_then(OperationValue::as_object) {
                    let bins = hist.get("bins").and_then(OperationValue::as_u64).unwrap_or(0);
                    let samples: u64 = hist
                        .get("luma")
                        .and_then(OperationValue::as_array)
                        .map(|arr| arr.iter().filter_map(OperationValue::as_u64).sum())
                        .unwrap_or(0);
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Histogram: {bins} bins across red, green, blue, and luma  ·  {samples} samples per channel"
                        ),
                    );
                }
            }
        }
        "grade" => {
            let width = response["width"].as_u64().unwrap_or(0);
            let height = response["height"].as_u64().unwrap_or(0);
            let frames = response["frames"].as_u64().unwrap_or(1);
            let frame_idx = response["frame"].as_u64().unwrap_or(0);
            let ts_ms = response["timestamp_ms"].as_u64().unwrap_or(0);
            let frame_summary = if response["output_format"] == "mov" {
                format!("{frames} frames exported")
            } else if frames > 1 {
                format!("{frames} frames, selected #{frame_idx} @ {ts_ms} ms")
            } else {
                format!("{frames} frame")
            };
            let intensity = response["lut_intensity"].as_f64().unwrap_or(1.0);
            push_wrapped(
                &mut lines,
                format!(
                    "Colour grading  ·  Action: grade  ·  Picture: {width}x{height} ({frame_summary})  ·  Workers: {workers}"
                ),
            );
            if let Some(source) = response["source"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Source: {source}"));
            }
            if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output: {output}"));
            }
            if let Some(lut) = response["lut"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(
                    &mut lines,
                    format!("Cube LUT: {lut}  ·  Strength: {intensity:.2}"),
                );
            } else {
                push_wrapped(
                    &mut lines,
                    format!("Cube LUT: none  ·  Strength: {intensity:.2}"),
                );
            }
        }
        "export_lut" => {
            let edge = response["lut_edge"].as_u64().unwrap_or(0);
            let samples = response["samples"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!(
                    "Cube LUT export  ·  Action: export_lut  ·  Grid: {edge}x{edge}x{edge} ({samples} samples)  ·  Workers: {workers}"
                ),
            );
            if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output: {output}"));
            }
        }
        other => {
            push_wrapped(
                &mut lines,
                format!("Colour grading  ·  Action: {other}  ·  Workers: {workers}"),
            );
        }
    }
    if let Some(error) = response["report_error"].as_str() {
        push_wrapped(&mut lines, format!("Report could not be saved. {error}"));
    }
    lines
}

/// One measurement as a labeled line: the level, the spread, the colour and
/// the cast the samples carry.
fn clip_color_match_signature_line(signature: &OperationValue) -> String {
    let reading = |value: &OperationValue| {
        value.as_f64().map_or_else(|| "—".to_owned(), |v| format!("{v:.3}"))
    };
    let balance = &signature["white_balance"];
    format!(
        "Exposure {}  ·  Contrast {}  ·  Saturation {}  ·  Balance R {} G {} B {}",
        reading(&signature["exposure"]),
        reading(&signature["contrast"]),
        reading(&signature["saturation"]),
        reading(&balance["red"]),
        reading(&balance["green"]),
        reading(&balance["blue"]),
    )
}

/// The lines the operations panel shows for a clip colour match receipt.
///
/// Every line names what was measured and what was written, so the panel
/// never has to show the receipt's own JSON.
fn format_clip_color_match_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("analyze");
    let strength = response["match_strength"].as_f64().unwrap_or(1.0);
    let consistency = response["consistency"].as_str().unwrap_or("sequence");
    let attributes = response["attributes"].as_array().map(|rows| rows.as_slice()).unwrap_or(&[]);
    let names = attributes
        .iter()
        .filter_map(OperationValue::as_str)
        .map(|name| name.replace('_', " "))
        .collect::<Vec<_>>()
        .join(", ");
    push_wrapped(
        &mut lines,
        format!(
            "Clip colour match  ·  Action: {action}  ·  Strength: {strength:.2}  ·  \
             Consistency: {consistency}  ·  Matched: {names}"
        ),
    );
    if let Some(reference) = response.get("reference").filter(|value| value.is_object()) {
        if let Some(path) = reference["path"].as_str() {
            push_wrapped(&mut lines, format!("Reference: {path}"));
        }
        push_wrapped(
            &mut lines,
            format!("  {}", clip_color_match_signature_line(&reference["signature"])),
        );
    }
    // A preview carries the frame it looked at, so the panel shows that
    // frame rather than the whole sequence.
    let preview = response["preview"]
        .as_array()
        .map(|rows| rows.as_slice())
        .unwrap_or(&[]);
    let shots = if preview.is_empty() {
        response["shots"].as_array().map(|rows| rows.as_slice()).unwrap_or(&[])
    } else {
        preview
    };
    for shot in shots {
        let target = shot["target"].as_str().unwrap_or_default();
        push_wrapped(&mut lines, format!("Target: {target}"));
        if let (Some(frame), Some(ms)) = (shot["frame"].as_u64(), shot["timestamp_ms"].as_u64()) {
            push_wrapped(&mut lines, format!("  Frame {frame}  ·  {ms} ms"));
        }
        push_wrapped(
            &mut lines,
            format!("  Before  {}", clip_color_match_signature_line(&shot["before"])),
        );
        push_wrapped(
            &mut lines,
            format!("  After   {}", clip_color_match_signature_line(&shot["after"])),
        );
        let exposure = shot["residual"]["exposure"].as_f64().unwrap_or(0.0);
        let contrast = shot["residual"]["contrast"].as_f64().unwrap_or(0.0);
        let saturation = shot["residual"]["saturation"].as_f64().unwrap_or(0.0);
        push_wrapped(
            &mut lines,
            format!(
                "  Left    Exposure {exposure:.4}  ·  Contrast {contrast:.4}  ·  \
                 Saturation {saturation:.4}"
            ),
        );
    }
    let outputs = response["outputs"].as_array().map(|rows| rows.as_slice()).unwrap_or(&[]);
    for output in outputs {
        if let Some(path) = output["output"].as_str() {
            push_wrapped(&mut lines, format!("Matched clip: {path}"));
            if let (Some(frames), Some(depth), Some(format)) = (
                output["frames"].as_u64(),
                output["output_depth"].as_u64(),
                output["output_format"].as_str(),
            ) {
                let unit = if frames == 1 { "frame" } else { "frames" };
                push_wrapped(&mut lines, format!("  {}  ·  {frames} {unit}  ·  {depth}-bit", format.to_uppercase()));
            }
        }
    }
    if let Some(path) = response["lut"].as_str() {
        push_wrapped(&mut lines, format!("Look up table: {path}"));
    }
    if let Some(path) = response["report"].as_str() {
        push_wrapped(&mut lines, format!("Report: {path}"));
    }
    if let Some(error) = response["report_error"].as_str() {
        push_wrapped(&mut lines, format!("Report unavailable · {error}"));
    }
    lines
}

/// One destination as a labeled line. The stream key never appears: the
/// operation redacts it and the line says only whether a key is held.
fn streaming_target_line(target: &OperationValue) -> String {
    let name = target["name"].as_str().unwrap_or("?");
    let id = target["id"].as_str().unwrap_or("?");
    let protocol = target["protocol"].as_str().unwrap_or("?");
    let state = target["state_label"]
        .as_str()
        .or_else(|| target["state"].as_str())
        .unwrap_or("?");
    let enabled = match target["enabled"].as_bool() {
        Some(true) => "  ·  enabled",
        Some(false) => "  ·  disabled",
        None => "",
    };
    let key = if target["has_stream_key"].as_bool().unwrap_or(false) {
        "  ·  stream key held"
    } else {
        "  ·  no stream key"
    };
    format!("{name} ({id})  ·  {protocol}  ·  {state}{enabled}{key}")
}

fn format_transport_rist_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("inspect");
    let profile = response["profile"]
        .as_str()
        .or_else(|| response["config"]["profile"].as_str())
        .unwrap_or("main");
    let enc = response["encryption"]
        .as_str()
        .or_else(|| response["config"]["encryption"].as_str())
        .unwrap_or("none");
    push_wrapped(
        &mut lines,
        format!("RIST {action}  ·  profile: {profile}  ·  encryption: {enc}"),
    );
    if let Some(cfg) = response["config"].as_object() {
        let buf = cfg.get("buffer_ms").and_then(OperationValue::as_u64).unwrap_or(200);
        let mtu = cfg.get("mtu").and_then(OperationValue::as_u64).unwrap_or(1316);
        let tunnel = cfg
            .get("tunnel_mode")
            .and_then(OperationValue::as_str)
            .unwrap_or("reduced_overhead");
        let nack = cfg
            .get("nack_mode")
            .and_then(OperationValue::as_str)
            .unwrap_or("range");
        push_wrapped(
            &mut lines,
            format!("Buffer: {buf} ms  ·  MTU: {mtu} B  ·  Tunnel: {tunnel}  ·  NACK: {nack}"),
        );
    }
    if let Some(reachable) = response["reachable"].as_bool() {
        let status = if reachable { "reachable" } else { "unreachable" };
        let responses = response["responses_received"].as_u64().unwrap_or(0);
        let rtt_str = match response["rtt_ms"].as_f64() {
            Some(ms) => format!("{ms:.2} ms"),
            None => "unknown".to_string(),
        };
        let elapsed = response["elapsed_ms"].as_f64().unwrap_or(0.0);
        push_wrapped(
            &mut lines,
            format!("Probe: {status} ({responses} responses)  ·  RTT: {rtt_str}  ·  Elapsed: {elapsed:.1} ms"),
        );
    } else if let Some(obs) = response["observations"].as_str() {
        let active = response["active_sessions"].as_u64().unwrap_or(0);
        let completed = response["completed_sessions"].as_u64().unwrap_or(0);
        push_wrapped(
            &mut lines,
            format!("Sessions: {active} active, {completed} completed  ·  Observations: {obs}"),
        );
    }
    if let Some(bytes) = response["bytes"].as_u64() {
        let pkts = response["packet_count"].as_u64().unwrap_or(0);
        push_wrapped(&mut lines, format!("Transferred: {bytes} bytes ({pkts} RTP packets)"));
    } else if let Some(count) = response["count"].as_u64() {
        push_wrapped(&mut lines, format!("Live media packets: {count}"));
    }
    if let Some(stats) = response["stats"].as_object() {
        let rtx = stats
            .get("retransmitted_packets")
            .and_then(OperationValue::as_u64)
            .unwrap_or(0);
        let rec = stats
            .get("recovered_packets")
            .and_then(OperationValue::as_u64)
            .unwrap_or(0);
        let nacks_s = stats
            .get("nacks_sent")
            .and_then(OperationValue::as_u64)
            .unwrap_or(0);
        let nacks_r = stats
            .get("nacks_received")
            .and_then(OperationValue::as_u64)
            .unwrap_or(0);
        let rtt = stats
            .get("rtt_ms")
            .and_then(OperationValue::as_f64)
            .unwrap_or(0.0);
        let jitter = stats
            .get("jitter_ms")
            .and_then(OperationValue::as_f64)
            .unwrap_or(0.0);
        let qual_display = match stats.get("quality_percent").and_then(OperationValue::as_f64) {
            Some(q) => format!("{q:.1}%"),
            None => "unknown".to_string(),
        };
        push_wrapped(
            &mut lines,
            format!(
                "ARQ: rtx={rtx} recovered={rec} nacks={nacks_s}/{nacks_r}  ·  RTT: {rtt:.1} ms  ·  Jitter: {jitter:.1} ms  ·  Quality: {qual_display}"
            ),
        );
    }
    lines
}

fn format_streaming_outputs_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let targets = response["targets"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    match response["action"].as_str().unwrap_or("") {
        "add" => {
            if let Some(target) = response["target"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Destination held: {}",
                        streaming_target_line(&OperationValue::Object(target.clone()))
                    ),
                );
            }
            push_wrapped(
                &mut lines,
                format!(
                    "Destinations held: {}",
                    response["count"].as_u64().unwrap_or(0)
                ),
            );
        }
        "remove" => {
            if let Some(removed) = response["removed"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Destination removed: {}",
                        streaming_target_line(&OperationValue::Object(removed.clone()))
                    ),
                );
            }
            push_wrapped(
                &mut lines,
                format!(
                    "Destinations left: {}",
                    response["count"].as_u64().unwrap_or(0)
                ),
            );
        }
        "list" => {
            if targets.is_empty() {
                push_wrapped(&mut lines, "No destinations held");
            } else {
                push_wrapped(&mut lines, format!("{} destinations held:", targets.len()));
                for target in targets {
                    push_wrapped(&mut lines, format!("  {}", streaming_target_line(target)));
                }
            }
        }
        "status" => {
            if let Some(target) = response["target"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Destination: {}",
                        streaming_target_line(&OperationValue::Object(target.clone()))
                    ),
                );
                if let Some(error) = target["last_error"].as_str().filter(|s| !s.is_empty()) {
                    push_wrapped(&mut lines, format!("Last error: {error}"));
                }
                push_wrapped(
                    &mut lines,
                    format!(
                        "Reconnect attempts: {}  ·  Frames sent: {}",
                        target["reconnect_attempts"].as_u64().unwrap_or(0),
                        target["frames_sent"].as_u64().unwrap_or(0)
                    ),
                );
                push_wrapped(
                    &mut lines,
                    format!(
                        "Picture bytes: {}  ·  Wire bytes: {}",
                        format_byte_count(target["bytes_sent"].as_u64().unwrap_or(0)),
                        format_byte_count(target["wire_bytes"].as_u64().unwrap_or(0))
                    ),
                );
                return lines;
            }
            push_wrapped(
                &mut lines,
                format!(
                    "{} destinations held  ·  {} live",
                    response["count"].as_u64().unwrap_or(0),
                    response["live_count"].as_u64().unwrap_or(0)
                ),
            );
            for target in targets {
                push_wrapped(&mut lines, format!("  {}", streaming_target_line(target)));
            }
            let vcam = &response["vcam"];
            push_wrapped(
                &mut lines,
                format!(
                    "Camera: {}x{} at {} fps  ·  {}  ·  {}  ·  {}",
                    vcam["width"].as_u64().unwrap_or(0),
                    vcam["height"].as_u64().unwrap_or(0),
                    vcam["frame_rate"].as_u64().unwrap_or(0),
                    vcam["preferred_format"].as_str().unwrap_or("?"),
                    if vcam["published"].as_bool().unwrap_or(false) {
                        "running"
                    } else {
                        "stopped"
                    },
                    if vcam["supported_formats"]
                        .as_array()
                        .is_some_and(|formats| formats.is_empty())
                    {
                        "no layouts"
                    } else {
                        "layouts held"
                    }
                ),
            );
            let ladder = &response["ladder"];
            push_wrapped(
                &mut lines,
                format!(
                    "Bitrate ladder: rung {} of {}  ·  {} kbps",
                    ladder["rung"].as_u64().unwrap_or(0) + 1,
                    ladder["rungs"]
                        .as_array()
                        .map_or(0, |rungs| rungs.len() as u64),
                    ladder["bitrate_kbps"].as_u64().unwrap_or(0)
                ),
            );
            let reconnect = &response["reconnect"];
            push_wrapped(
                &mut lines,
                format!(
                    "Reconnect: {} ms initial wait  ·  growth x{}  ·  {}",
                    reconnect["initial_delay_ms"].as_u64().unwrap_or(0),
                    reconnect["growth"].as_f64().unwrap_or(0.0),
                    match reconnect["max_attempts"].as_u64() {
                        Some(max) => format!("{max} attempts"),
                        None => "unlimited attempts".to_string(),
                    }
                ),
            );
            let fanout = &response["fanout"];
            push_wrapped(
                &mut lines,
                format!(
                    "Fan-out totals: {} pictures",
                    fanout["frames_published"].as_u64().unwrap_or(0)
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Picture bytes: {}  ·  Wire bytes: {}",
                    format_byte_count(fanout["bytes_published"].as_u64().unwrap_or(0)),
                    format_byte_count(fanout["wire_bytes_published"].as_u64().unwrap_or(0))
                ),
            );
        }
        "fanout" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Fan-out: {} pictures  ·  {} delivered  ·  coverage {}%",
                    response["frames"].as_u64().unwrap_or(0),
                    response["published"].as_u64().unwrap_or(0),
                    response["coverage_percent"].as_f64().unwrap_or(0.0)
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Picture bytes: {}  ·  Wire bytes: {}",
                    format_byte_count(response["bytes"].as_u64().unwrap_or(0)),
                    format_byte_count(response["wire_bytes"].as_u64().unwrap_or(0))
                ),
            );
            for target in targets {
                lines.push(format!(
                    "  {}  ·  {}  ·  {} frames  ·  {}  ·  {} on the wire",
                    target["name"].as_str().unwrap_or("?"),
                    target["state_label"]
                        .as_str()
                        .or_else(|| target["state"].as_str())
                        .unwrap_or("?"),
                    target["frames_sent"].as_u64().unwrap_or(0),
                    format_byte_count(target["bytes_sent"].as_u64().unwrap_or(0)),
                    format_byte_count(target["wire_bytes"].as_u64().unwrap_or(0))
                ));
            }
            let refused = response["refused"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for entry in refused {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Refused {}: {}",
                        entry["id"].as_str().unwrap_or("?"),
                        entry["reason"].as_str().unwrap_or("?")
                    ),
                );
            }
            push_wrapped(
                &mut lines,
                format!(
                    "Fan-out totals: {} pictures",
                    response["frames_published"].as_u64().unwrap_or(0)
                ),
            );
        }
        "rate_step" => {
            let decision = &response["decision"];
            let decision_text = match decision["decision"].as_str().unwrap_or("unchanged") {
                "stepped_down" => format!(
                    "stepped down {} -> {} kbps",
                    decision["from_kbps"].as_u64().unwrap_or(0),
                    decision["to_kbps"].as_u64().unwrap_or(0)
                ),
                "stepped_up" => format!(
                    "stepped up {} -> {} kbps",
                    decision["from_kbps"].as_u64().unwrap_or(0),
                    decision["to_kbps"].as_u64().unwrap_or(0)
                ),
                _ => "no step taken".to_string(),
            };
            push_wrapped(
                &mut lines,
                format!(
                    "Bitrate ladder: rung {} -> rung {}  ·  {} -> {} kbps  ·  {decision_text}",
                    response["previous_rung"].as_u64().unwrap_or(0) + 1,
                    response["rung"].as_u64().unwrap_or(0) + 1,
                    response["previous_bitrate_kbps"].as_u64().unwrap_or(0),
                    response["bitrate_kbps"].as_u64().unwrap_or(0)
                ),
            );
        }
        "reconnect" => {
            let mut summary = format!(
                "Destination {}: {}  ·  {}  ·  attempt {}",
                response["id"].as_str().unwrap_or("?"),
                response["outcome"].as_str().unwrap_or("?"),
                response["state_label"]
                    .as_str()
                    .or_else(|| response["state"].as_str())
                    .unwrap_or("?"),
                response["attempts"].as_u64().unwrap_or(0)
            );
            if let Some(delay) = response["delay_ms"].as_u64() {
                summary.push_str(&format!("  ·  next try in {delay} ms"));
            }
            if response["given_up"].as_bool().unwrap_or(false) {
                summary.push_str("  ·  given up");
            }
            push_wrapped(&mut lines, summary);
        }
        "record_template" => {
            if let Some(rendered) = response["rendered"].as_str() {
                push_wrapped(&mut lines, format!("Rendered file name: {rendered}"));
                if let Some(template) = response["template"].as_object() {
                    push_wrapped(
                        &mut lines,
                        format!(
                            "From template {}: {}",
                            template["name"].as_str().unwrap_or("?"),
                            template["pattern"].as_str().unwrap_or("?")
                        ),
                    );
                }
                return lines;
            }
            if let Some(removed) = response["removed"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Recording template removed: {} ({})",
                        removed["name"].as_str().unwrap_or("?"),
                        removed["pattern"].as_str().unwrap_or("?")
                    ),
                );
            } else if let Some(template) = response["template"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Recording template held: {} ({})",
                        template["name"].as_str().unwrap_or("?"),
                        template["pattern"].as_str().unwrap_or("?")
                    ),
                );
            }
            let templates = response["templates"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if !templates.is_empty() {
                lines.push(format!("{} recording templates held:", templates.len()));
                for template in templates {
                    lines.push(format!(
                        "  {} ({})",
                        template["name"].as_str().unwrap_or("?"),
                        template["pattern"].as_str().unwrap_or("?")
                    ));
                }
            } else if response["removed"].is_null() && response["template"].is_null() {
                lines.push("No recording templates held".into());
            }
            if let Some(count) = response["count"].as_u64() {
                if response["template"].is_object() || !response["removed"].is_null() {
                    push_wrapped(&mut lines, format!("Templates held: {count}"));
                }
            }
        }
        "vcam" => {
            let vcam = &response["vcam"];
            push_wrapped(
                &mut lines,
                format!(
                    "Camera: {}x{} at {} fps  ·  ring of {}  ·  preferred {}  ·  {} layouts held  ·  {}",
                    vcam["width"].as_u64().unwrap_or(0),
                    vcam["height"].as_u64().unwrap_or(0),
                    vcam["frame_rate"].as_u64().unwrap_or(0),
                    vcam["buffer_frames"].as_u64().unwrap_or(0),
                    vcam["preferred_format"].as_str().unwrap_or("?"),
                    vcam["supported_formats"]
                        .as_array()
                        .map_or(0, |formats| formats.len() as u64),
                    if response["published"].as_bool().unwrap_or(false) {
                        "a picture published"
                    } else {
                        "configured"
                    }
                ),
            );
            if response["published"].as_bool().unwrap_or(false) {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Publish: accepted {}  ·  overwrote {}  ·  dropped frames {}",
                        if response["accepted"].as_bool().unwrap_or(false) {
                            "yes"
                        } else {
                            "no"
                        },
                        if response["overwrote"].as_bool().unwrap_or(false) {
                            "yes"
                        } else {
                            "no"
                        },
                        response["dropped_frames"].as_u64().unwrap_or(0)
                    ),
                );
            }
        }
        "hotkey" => {
            if let Some(bound) = response["bound"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Key bound: {}  ·  {}  ·  focus {}",
                        bound["chord"].as_str().unwrap_or("?"),
                        bound["binding_label"]
                            .as_str()
                            .or_else(|| bound["binding"].as_str())
                            .unwrap_or("?"),
                        bound["focus_label"]
                            .as_str()
                            .or_else(|| bound["focus"].as_str())
                            .unwrap_or("?")
                    ),
                );
            } else if let Some(removed) = response["removed"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Key unbound: {}",
                        removed["chord"].as_str().unwrap_or("?")
                    ),
                );
            } else if response["triggered"].as_bool().unwrap_or(false) {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Key {}: {}  ·  {}",
                        if response["acted"].as_bool().unwrap_or(false) {
                            "triggered"
                        } else {
                            "pressed without effect"
                        },
                        response["chord"].as_str().unwrap_or("?"),
                        response["binding_label"]
                            .as_str()
                            .or_else(|| response["binding"].as_str())
                            .unwrap_or("?")
                    ),
                );
            } else {
                let bindings = response["bindings"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if bindings.is_empty() {
                    lines.push("No keys bound".into());
                } else {
                    lines.push(format!("{} keys bound:", bindings.len()));
                    for binding in bindings {
                        lines.push(format!(
                            "  {}  ·  {}  ·  focus {}",
                            binding["chord"].as_str().unwrap_or("?"),
                            binding["binding_label"]
                                .as_str()
                                .or_else(|| binding["binding"].as_str())
                                .unwrap_or("?"),
                            binding["focus_label"]
                                .as_str()
                                .or_else(|| binding["focus"].as_str())
                                .unwrap_or("?")
                        ));
                    }
                }
            }
            let conflicts = response["conflicts"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            for conflict in conflicts {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Conflict on {}: {} and {}",
                        conflict["chord"].as_str().unwrap_or("?"),
                        conflict["first"].as_str().unwrap_or("?"),
                        conflict["second"].as_str().unwrap_or("?")
                    ),
                );
            }
            if let Some(count) = response["count"].as_u64() {
                if response["bound"].is_object() || !response["removed"].is_null() {
                    push_wrapped(&mut lines, format!("Keys bound: {count}"));
                }
            }
        }
        other => {
            let label = if other.is_empty() { "completed" } else { other };
            push_wrapped(&mut lines, format!("Streaming outputs: {label}"));
        }
    }
    if lines.is_empty() {
        push_wrapped(&mut lines, "Streaming outputs: completed");
    }
    lines
}

/// The human-readable lines of a restore presets answer. The result panel
/// never shows raw JSON: every action and geometry-plan answer formats cleanly.
fn format_restore_presets_lines(response: &OperationValue) -> Vec<String> {
    use crate::restore_presets::SourceClass;
    let mut lines = Vec::new();
    if let Some(error) = response["error"].as_str() {
        push_wrapped(&mut lines, format!("Error: {error}"));
        return lines;
    }
    if let Some(presets) = response["presets"]
        .as_array()
        .filter(|_| response["action"].as_str() != Some("export"))
    {
        let count = response["count"].as_u64().unwrap_or(presets.len() as u64);
        lines.push(format!("Restoration presets: {count}"));
        for preset in presets {
            let id = preset["id"].as_str().unwrap_or("?");
            let label = preset["label"].as_str().unwrap_or("");
            let class = preset["class"].as_str().unwrap_or("?");
            let low = preset["source_height"].as_u64().unwrap_or(0);
            let high = preset["default_height"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("  {id}  ·  {label}  ·  {class} material, {low} to {high} lines"),
            );
        }
        return lines;
    }
    if response["defaults"].is_object() {
        let defaults = &response["defaults"];
        let preset = defaults["default_preset"].as_str().unwrap_or("");
        let resolves = defaults["default_preset_resolves"].as_bool().unwrap_or(false);
        let height = defaults["target_height"].as_u64().unwrap_or(0);
        let ai = defaults["ai_refine"].as_bool().unwrap_or(false);
        let containers: Vec<&str> = response["containers"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(OperationValue::as_str)
            .collect();
        lines.push("Restore presets operation".to_owned());
        if let Some(actions) = response["actions"].as_array() {
            let actions: Vec<&str> = actions
                .iter()
                .filter_map(OperationValue::as_str)
                .collect();
            push_wrapped(&mut lines, format!("Actions: {}", actions.join(", ")));
        }
        push_wrapped(
            &mut lines,
            format!(
                "Presets: {}  ·  containers: {}",
                response["presets"].as_u64().unwrap_or(0),
                containers.join(", ")
            ),
        );
        let preset_text = if preset.is_empty() {
            "(none named)".to_owned()
        } else if resolves {
            preset.to_owned()
        } else {
            format!("{preset} (not in the catalog)")
        };
        let height_text = if height == 0 {
            "the preset's own".to_owned()
        } else {
            format!("{height} lines")
        };
        push_wrapped(
            &mut lines,
            format!(
                "Defaults: preset {preset_text}  ·  target height {height_text}  ·  AI refine {}",
                if ai { "on" } else { "off" }
            ),
        );
        if let Some(note) = ai_note(response) {
            push_wrapped(&mut lines, note);
        }
        return lines;
    }
    if response["action"].as_str() == Some("preview") && response["metrics"].is_object() {
        let preset_id = response["preset"]["id"].as_str().unwrap_or("?");
        let frame_idx = response["frame_index"].as_u64().unwrap_or(0);
        lines.push(format!("Preview for {preset_id} (frame {frame_idx})"));
        let metrics = &response["metrics"];
        push_wrapped(
            &mut lines,
            format!(
                "Metrics: luma {:.1} -> {:.1}  ·  MAE {:.3}  ·  PSNR {:.2} dB",
                metrics["before_luma_mean"].as_f64().unwrap_or(0.0),
                metrics["after_luma_mean"].as_f64().unwrap_or(0.0),
                metrics["luma_mae"].as_f64().unwrap_or(0.0),
                metrics["psnr_db"].as_f64().unwrap_or(0.0),
            ),
        );
        if let Some(out) = response["preview_output"]["path"].as_str() {
            push_wrapped(&mut lines, format!("Split preview saved: {out}"));
        }
        return lines;
    }
    if matches!(
        response["action"].as_str(),
        Some("save" | "duplicate" | "delete" | "import" | "export")
    ) {
        let action = response["action"].as_str().unwrap_or("update");
        match action {
            "save" => {
                let id = response["preset"]["id"].as_str().unwrap_or("?");
                let verb = if response["updated"].as_bool().unwrap_or(false) {
                    "Updated"
                } else {
                    "Saved"
                };
                lines.push(format!("{verb} custom preset {id}"));
            }
            "duplicate" => {
                let src = response["source_id"].as_str().unwrap_or("?");
                let dst = response["preset"]["id"].as_str().unwrap_or("?");
                lines.push(format!("Duplicated preset {src} as {dst}"));
            }
            "delete" => {
                let id = response["deleted"].as_str().unwrap_or("?");
                lines.push(format!("Deleted custom preset {id}"));
                if response["default_preset_reset"].as_bool().unwrap_or(false) {
                    lines.push(
                        "Reset saved default restoration preset to built-in default".to_owned(),
                    );
                }
            }
            "import" => {
                let count = response["count"].as_u64().unwrap_or(0);
                lines.push(format!("Imported {count} custom preset(s)"));
            }
            "export" => {
                let count = response["count"].as_u64().unwrap_or(0);
                if let Some(path) = response["output"].as_str() {
                    lines.push(format!("Exported {count} preset(s) to {path}"));
                } else {
                    lines.push(format!("Exported {count} preset(s)"));
                }
            }
            _ => {}
        }
        return lines;
    }
    if response["audit"].is_object() {
        let preset = &response["preset"];
        let id = preset["id"].as_str().unwrap_or("?");
        let label = preset["label"].as_str().unwrap_or("");
        lines.push(format!("Restored {id} — {label}"));
        if let Some(path) = response["source"]["path"].as_str() {
            let width = response["source"]["width"].as_u64().unwrap_or(0);
            let height = response["source"]["height"].as_u64().unwrap_or(0);
            let codec = response["source"]["codec"].as_str().unwrap_or("?");
            push_wrapped(&mut lines, format!("Source: {path}  ·  {width}x{height} {codec}"));
        }
        if let Some(path) = response["output"]["path"].as_str() {
            let width = response["output"]["width"].as_u64().unwrap_or(0);
            let height = response["output"]["height"].as_u64().unwrap_or(0);
            let container = response["output"]["container"].as_str().unwrap_or("?");
            let pictures = response["output"]["pictures"].as_u64().unwrap_or(0);
            let fps = response["output"]["fps"].as_array();
            let (num, den) = fps.map_or((0, 0), |fps| (
                fps.first().and_then(OperationValue::as_u64).unwrap_or(0),
                fps.get(1).and_then(OperationValue::as_u64).unwrap_or(1),
            ));
            let kbps = response["output"]["bitrate_kbps"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!(
                    "Output: {path}  ·  {container}  ·  {width}x{height}  ·  {pictures} picture(s) at {num}/{den} fps  ·  {kbps} kbps"
                ),
            );
        }
        if let Some(sound) = response["sound"].as_object() {
            let tracks = sound["tracks"].as_u64().unwrap_or(0);
            if sound["carried"].as_bool().unwrap_or(false) {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Sound: {tracks} track(s) on the source, the primary one carried at {} Hz, {} channel(s), {} sample(s)",
                        sound["sample_rate"].as_u64().unwrap_or(0),
                        sound["channels"].as_u64().unwrap_or(0),
                        sound["samples"].as_u64().unwrap_or(0),
                    ),
                );
            } else {
                push_wrapped(
                    &mut lines,
                    format!("Sound: {tracks} track(s) on the source, none carried"),
                );
            }
        }
        if let Some(recipe) = response["recipe"].as_object() {
            push_wrapped(&mut lines, format_recipe(recipe));
        }
        if let Some(note) = ai_note(response) {
            push_wrapped(&mut lines, note);
        }
        let audit = &response["audit"];
        let clean = audit["clean"].as_bool().unwrap_or(false);
        push_wrapped(
            &mut lines,
            format!(
                "Audit: {}  ·  {} bytes  ·  {}",
                audit["container"].as_str().unwrap_or("unknown"),
                audit["bytes"].as_u64().unwrap_or(0),
                if clean { "clean" } else { "findings" }
            ),
        );
        for finding in audit["findings"].as_array().into_iter().flatten() {
            if let Some(text) = finding.as_str() {
                push_wrapped(&mut lines, format!("  {text}"));
            }
        }
        return lines;
    }
    if let Some(preset) = response["preset"].as_object() {
        let id = preset.get("id").and_then(|v| v.as_str()).unwrap_or("?");
        let label = preset.get("label").and_then(|v| v.as_str()).unwrap_or(id);
        let class_label = preset
            .get("class")
            .and_then(|v| v.as_str())
            .and_then(SourceClass::parse)
            .map(SourceClass::label)
            .unwrap_or("General");
        lines.push(format!("Preset {id}: {label} ({class_label})"));
        if let Some(desc) = preset.get("description").and_then(|v| v.as_str()) {
            push_wrapped(&mut lines, desc.to_owned());
        }
        if let Some(recipe) = preset.get("recipe").and_then(OperationValue::as_object) {
            push_wrapped(&mut lines, format_recipe(recipe));
        }
        if let Some(note) = ai_note(response) {
            push_wrapped(&mut lines, note);
        }
        return lines;
    }
    if response["plan"].is_object() {
        let id = response["id"].as_str().unwrap_or("?");
        let label = response["label"].as_str().unwrap_or("");
        let plan = &response["plan"];
        let sw = plan["sw"].as_u64().unwrap_or(0);
        let sh = plan["sh"].as_u64().unwrap_or(0);
        let ow = plan["ow"].as_u64().unwrap_or(0);
        let oh = plan["oh"].as_u64().unwrap_or(0);
        if let Some(path) = response["source"]["path"].as_str() {
            lines.push(format!("Plan for {id} — {label}"));
            let width = response["source"]["width"].as_u64().unwrap_or(0);
            let height = response["source"]["height"].as_u64().unwrap_or(0);
            let codec = response["source"]["codec"].as_str().unwrap_or("?");
            push_wrapped(&mut lines, format!("Source: {path}  ·  {width}x{height} {codec}"));
            push_wrapped(&mut lines, format!("Geometry: {sw}x{sh} to {ow}x{oh}"));
        } else {
            lines.push(format!("Plan {id}: {sw}x{sh} -> {ow}x{oh}"));
        }
        if let Some(recipe) = response["recipe"].as_object() {
            push_wrapped(&mut lines, format_recipe(recipe));
        }
        if let Some(note) = ai_note(response) {
            push_wrapped(&mut lines, note);
        }
        return lines;
    }
    if response["recipe"].is_object() {
        let id = response["id"].as_str().unwrap_or("?");
        let label = response["label"].as_str().unwrap_or("");
        let class = response["class"].as_str().unwrap_or("?");
        lines.push(format!("{id} — {label}"));
        if let Some(description) = response["description"].as_str().filter(|s| !s.is_empty()) {
            push_wrapped(&mut lines, description);
        }
        push_wrapped(
            &mut lines,
            format!(
                "Class: {class}  ·  source {} lines  ·  default {} lines  ·  max {} lines",
                response["source_height"].as_u64().unwrap_or(0),
                response["default_height"].as_u64().unwrap_or(0),
                response["max_height"].as_u64().unwrap_or(0),
            ),
        );
        if let Some(recipe) = response["recipe"].as_object() {
            push_wrapped(&mut lines, format_recipe(recipe));
        }
        if let Some(note) = ai_note(response) {
            push_wrapped(&mut lines, note);
        }
        return lines;
    }
    lines
}

fn format_timecode_slate_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("burn");
    let width = response["width"].as_u64().unwrap_or(0);
    let height = response["height"].as_u64().unwrap_or(0);
    let format = response["output_format"].as_str().unwrap_or("");
    let depth = response["bit_depth"].as_u64();
    let depth_suffix = depth.map(|d| format!("  ·  {d}-bit")).unwrap_or_default();
    match action {
        "burn" => {
            let frames = response["frames"].as_u64().unwrap_or(0);
            let rate = response["frame_rate"].as_str().unwrap_or("");
            let drop = response["drop_frame"].as_bool().unwrap_or(false);
            let codec_suffix = response["codec"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(|c| format!("  ·  Codec: {c}"))
                .unwrap_or_default();
            push_wrapped(
                &mut lines,
                format!(
                    "Timecode burn-in  ·  Picture: {width}x{height}{depth_suffix}  ·  Frames: {frames}  ·  Clock: {rate}{}{codec_suffix}",
                    if drop { " (drop frame)" } else { "" }
                ),
            );
            if let Some(source) = response["source"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Source: {source}"));
            }
            if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output ({format}): {output}"));
            }
            if let Some(first) = response["first_timecode"].as_str().filter(|s| !s.is_empty()) {
                let last = response["last_timecode"].as_str().unwrap_or("");
                push_wrapped(&mut lines, format!("Clock: {first} to {last}"));
            } else if let Some(reading) = response["timecode"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Clock: {reading}"));
            }
            let slate_frames = response["slate_frames"].as_u64().unwrap_or(0);
            if slate_frames > 0 {
                push_wrapped(&mut lines, format!("Slate pictures: {slate_frames}"));
            }
            let audio = response["audio_tracks"].as_u64().unwrap_or(0);
            if audio > 0 {
                push_wrapped(&mut lines, format!("Audio tracks: {audio}"));
            }
            let mut enc_parts = Vec::new();
            if let Some(rc) = response["rate_control"].as_str().filter(|s| !s.is_empty()) {
                enc_parts.push(format!("Rate control: {rc}"));
            }
            if let Some(q) = response["quality"].as_u64() {
                enc_parts.push(format!("Quality: {q}"));
            }
            if let Some(kbps) = response["bitrate_kbps"].as_u64() {
                enc_parts.push(format!("Bitrate: {kbps} kbps"));
            }
            if let Some(gop) = response["gop"].as_u64() {
                enc_parts.push(format!("GOP: {gop} frames"));
            }
            if !enc_parts.is_empty() {
                push_wrapped(&mut lines, enc_parts.join("  ·  "));
            }
            if let Some(device) = response["execution_device"].as_str().filter(|s| !s.is_empty()) {
                let engine = response["execution_engine"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(|e| format!(" ({e})"))
                    .unwrap_or_default();
                let fallback = if response["fallback_used"].as_bool().unwrap_or(false) {
                    "  ·  CPU fallback"
                } else {
                    ""
                };
                push_wrapped(&mut lines, format!("Device: {device}{engine}{fallback}"));
            }
        }
        "slate" => {
            let rate = response["frame_rate"].as_str().unwrap_or("");
            let drop = response["drop_frame"].as_bool().unwrap_or(false);
            push_wrapped(
                &mut lines,
                format!(
                    "Broadcast slate  ·  Picture: {width}x{height}{depth_suffix}  ·  Clock: {rate}{}",
                    if drop { " (drop frame)" } else { "" }
                ),
            );
            if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output ({format}): {output}"));
            }
            if let Some(reading) = response["timecode"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Clock: {reading}"));
            }
        }
        "guides" => {
            let style = response["guide_style"].as_str().unwrap_or("outline");
            push_wrapped(
                &mut lines,
                format!("Safe areas  ·  Picture: {width}x{height}{depth_suffix}  ·  Style: {style}"),
            );
            if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output ({format}): {output}"));
            }
            let action_w = response["action_safe_width_pct"].as_f64().unwrap_or(0.0);
            let action_h = response["action_safe_height_pct"].as_f64().unwrap_or(0.0);
            let title_w = response["title_safe_width_pct"].as_f64().unwrap_or(0.0);
            let title_h = response["title_safe_height_pct"].as_f64().unwrap_or(0.0);
            push_wrapped(
                &mut lines,
                format!("Action safe: {action_w:.1}% x {action_h:.1}%"),
            );
            push_wrapped(
                &mut lines,
                format!("Title safe: {title_w:.1}% x {title_h:.1}%"),
            );
        }
        other => {
            push_wrapped(&mut lines, format!("Timecode overlays  ·  Action: {other}"));
        }
    }
    if let Some(error) = response["report_error"].as_str() {
        push_wrapped(&mut lines, format!("Report could not be saved: {error}"));
    }
    lines
}

fn format_render_delay_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("status");
    let capture_running = response["capture_running"].as_bool().unwrap_or(false);
    let default = &response["default"];
    let delay_ms = default["effective_delay_ms"].as_u64().unwrap_or(0);
    let unit = default["unit"].as_str().unwrap_or("milliseconds");
    let enabled = default["enabled"].as_bool().unwrap_or(false);
    push_wrapped(
        &mut lines,
        format!(
            "Render delay  ·  Action: {action}  ·  Default: {}  ·  Unit: {unit}",
            if enabled {
                format!("{delay_ms} ms")
            } else {
                "off".to_owned()
            }
        ),
    );
    if let Some(source) = response["source"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Source: {source}"));
    }
    if let Some(delay) = response.get("delay") {
        let held = delay["effective_delay_ms"].as_u64().unwrap_or(0);
        let delay_unit = delay["unit"].as_str().unwrap_or("milliseconds");
        let delay_enabled = delay["enabled"].as_bool().unwrap_or(false);
        push_wrapped(
            &mut lines,
            format!(
                "Delay: {}  ·  Unit: {delay_unit}",
                if delay_enabled {
                    format!("{held} ms")
                } else {
                    "off".to_owned()
                }
            ),
        );
    }
    if let Some(removed) = response["removed"].as_bool() {
        push_wrapped(
            &mut lines,
            if removed {
                "The source's delay was removed".to_owned()
            } else {
                "The source carried no delay".to_owned()
            },
        );
    }
    let listed = response["sources"].as_array().map(|a| a.len()).unwrap_or(0);
    push_wrapped(
        &mut lines,
        format!("Sources with their own delay: {listed}"),
    );
    if let Some(live) = response["capture_sources"].as_array() {
        if !live.is_empty() {
            for report in live {
                let source = report["source"].as_str().unwrap_or("");
                let held = report["effective_delay_ms"].as_u64().unwrap_or(0);
                let queued = report["queued_frames"].as_u64().unwrap_or(0);
                let released = report["released_frames"].as_u64().unwrap_or(0);
                let evicted = report["budget_evicted_frames"].as_u64().unwrap_or(0);
                let mut summary = format!(
                    "{source}: {held} ms held back  ·  Waiting: {queued}  ·  Released: {released}"
                );
                if evicted > 0 {
                    summary.push_str(&format!("  ·  Budget trimmed: {evicted}"));
                }
                push_wrapped(&mut lines, summary);
                if let Some(err) = report["last_budget_error"].as_str().filter(|s| !s.is_empty()) {
                    push_wrapped(&mut lines, format!("{source} budget note: {err}"));
                }
            }
        }
    }
    if let Some(budget) = response.get("memory_budget") {
        if let Some(mode) = budget["mode"].as_str() {
            push_wrapped(&mut lines, format!("Memory budget mode: {mode}"));
        }
    }
    push_wrapped(
        &mut lines,
        if capture_running {
            "A capture is running: the delay reaches it on the next frame".to_owned()
        } else {
            "No capture is running: the delay is saved and applies to the next capture".to_owned()
        },
    );
    lines
}

fn format_captions_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("report");
    let format = response["format"]
        .as_str()
        .unwrap_or("srt")
        .to_ascii_uppercase();
    let cues = response["cues"].as_u64().unwrap_or(0);
    let cue_word = if cues == 1 { "cue" } else { "cues" };
    let extra = &response["extra"];

    let headline = match action {
        "report" => {
            let chars = response["characters"].as_u64().unwrap_or(0);
            let overlaps = response["overlaps"].as_array().map_or(0, Vec::len);
            let overlap_word = if overlaps == 1 { "overlap" } else { "overlaps" };
            format!(
                "Caption report · Format: {format} · {cues} {cue_word} · {chars} chars · {overlaps} {overlap_word}"
            )
        }
        "convert" => format!("Converted captions · Format: {format} · {cues} {cue_word}"),
        "conform" => {
            let from = extra["from"]["label"].as_str().unwrap_or("?");
            let to = extra["to"]["label"].as_str().unwrap_or("?");
            format!(
                "Conformed captions · {from} -> {to} fps · Format: {format} · {cues} {cue_word}"
            )
        }
        "shift" => {
            let offset = extra["offset_ms"].as_i64().unwrap_or(0);
            format!(
                "Shifted captions ({offset:+} ms) · Format: {format} · {cues} {cue_word}"
            )
        }
        "fix_overlaps" => {
            let policy = extra["policy"].as_str().unwrap_or("report");
            let found = extra["overlaps"].as_array().map_or(0, Vec::len);
            let resolved = extra["resolved_to"].as_u64().unwrap_or(cues);
            format!(
                "Overlap repair ({policy}) · {found} found -> {resolved} {cue_word} · Format: {format}"
            )
        }
        "layout" => {
            let cols = extra["columns"].as_u64().unwrap_or(42);
            let max_lines = extra["max_lines"].as_u64().unwrap_or(2);
            let splits = extra["split_cues"].as_u64().unwrap_or(0);
            format!(
                "Caption layout · {cols} cols · max {max_lines} lines · {splits} splits · {cues} {cue_word} ({format})"
            )
        }
        "decode_cea" => match extra["cea"].as_str() {
            Some("708") => {
                let services = extra["services"].as_u64().unwrap_or(0);
                format!(
                    "Decoded CEA-708 · {services} service packets -> {cues} {cue_word} · Format: {format}"
                )
            }
            _ => {
                let channel = extra["channel"].as_u64().unwrap_or(1);
                let packets = extra["packets"].as_u64().unwrap_or(0);
                format!(
                    "Decoded CEA-608 (CC{channel}) · {packets} packets -> {cues} {cue_word} · Format: {format}"
                )
            }
        },
        other => format!("Captions ({other}) · Format: {format} · {cues} {cue_word}"),
    };
    push_wrapped(&mut lines, headline);

    if let Some(source) = response["source"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Source: {source}"));
    }
    if let Some(output) = response["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {output}"));
    }
    if action == "report" {
        if let (Some(first), Some(last)) = (
            response["first_start_ms"].as_u64(),
            response["last_end_ms"].as_u64(),
        ) {
            push_wrapped(
                &mut lines,
                format!(
                    "Span: {} -> {}",
                    crate::captions_engine::format_vtt_time(first),
                    crate::captions_engine::format_vtt_time(last),
                ),
            );
        }
        let rates = &response["frame_rates"];
        if let (Some(src), Some(dst)) = (
            rates["source"]["label"].as_str(),
            rates["target"]["label"].as_str(),
        ) {
            push_wrapped(&mut lines, format!("Frame rates: {src} -> {dst} fps"));
        }
        let layout = &response["layout"];
        if layout.is_object() {
            let cols = layout["columns"].as_u64().unwrap_or(0);
            let max_l = layout["max_lines"].as_u64().unwrap_or(0);
            let over = layout["over_max_lines"].as_u64().unwrap_or(0);
            let outside = layout["outside_safe_area"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!(
                    "Safe area: {cols} cols · max {max_l} lines · {over} over line limit · {outside} outside safe area"
                ),
            );
        }
    }
    lines
}

fn format_disc_mastering_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = response["action"].as_str().unwrap_or("master_iso");
    let verified_label = if response["verified"].as_bool().unwrap_or(false) {
        "verified"
    } else {
        "unverified"
    };

    match action {
        "list_burners" => {
            let count = response["count"].as_u64().unwrap_or(0);
            let writable = response["writable_count"].as_u64().unwrap_or(0);
            push_wrapped(
                &mut lines,
                format!("Optical burners: {count} detected  ·  Writable: {writable}"),
            );
            let burners = response["burners"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if burners.is_empty() {
                lines.push("No optical burner hardware detected on this host.".to_owned());
            } else {
                for b in burners {
                    let dev = b["device"].as_str().unwrap_or("drive");
                    let vendor = b["vendor"].as_str().unwrap_or("").trim();
                    let model = b["model"].as_str().unwrap_or("").trim();
                    let name = match (vendor.is_empty(), model.is_empty()) {
                        (false, false) => format!("{vendor} {model}"),
                        (false, true) => vendor.to_owned(),
                        (true, false) => model.to_owned(),
                        (true, true) => "Optical drive".to_owned(),
                    };
                    let tray = b["tray_state"].as_str().unwrap_or("unknown");
                    let profile = b["current_profile"].as_str().unwrap_or("none");
                    let status = b["disc_status"].as_str().unwrap_or("unknown");
                    let rw = if b["writable"].as_bool().unwrap_or(false) {
                        "writable"
                    } else {
                        "not writable"
                    };
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Drive {dev}: {name}  ·  Tray: {tray}  ·  Media: {profile} ({status}, {rw})"
                        ),
                    );
                    if let Some(note) = b["status_note"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("Status: {note}"));
                    }
                }
            }
        }
        "master_iso" | "append_session" => {
            let mode = if action == "append_session" {
                "append session"
            } else {
                "ISO/UDF image"
            };
            let fs_name = response["filesystem"].as_str().unwrap_or("iso9660_udf");
            let vol = response["volume_label"].as_str().unwrap_or("OPTICAL_DISC");
            let total_bytes = response["total_bytes"].as_u64().unwrap_or(0);
            let total_sectors = response["total_sectors"].as_u64().unwrap_or(0);
            let file_count = response["file_count"].as_u64().unwrap_or(0);
            let dir_count = response["directory_count"].as_u64().unwrap_or(0);
            let sessions = response["session_count"].as_u64().unwrap_or(1);
            let fin = if response["finalized"].as_bool().unwrap_or(true) {
                "finalized"
            } else {
                "open"
            };
            push_wrapped(
                &mut lines,
                format!(
                    "Disc mastering ({mode}): {verified_label}  ·  Filesystem: {fs_name}  ·  Volume: {vol}"
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Image: {} ({total_sectors} sector(s))  ·  Files: {file_count}  ·  Folders: {dir_count}  ·  Sessions: {sessions} ({fin})",
                    format_byte_count(total_bytes)
                ),
            );
            if let Some(out) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output: {out}"));
            }
            if let Some(sha) = response["sha256"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("SHA-256: {sha}"));
            }
            for f in response["files"].as_array().into_iter().flatten() {
                let dp = f["disc_path"].as_str().unwrap_or("file");
                let lba = f["lba"].as_u64().unwrap_or(0);
                let sz = f["size_bytes"].as_u64().unwrap_or(0);
                let sess = f["session"].as_u64().unwrap_or(1);
                push_wrapped(
                    &mut lines,
                    format!(
                        "File: {dp}  ·  LBA {lba}  ·  {}  ·  Session {sess}",
                        format_byte_count(sz)
                    ),
                );
            }
        }
        "author_dvd" => {
            let vol = response["volume_label"].as_str().unwrap_or("DVD_VIDEO");
            let title = response["menu_title"].as_str().unwrap_or(vol);
            let w = response["width"].as_u64().unwrap_or(720);
            let h = response["height"].as_u64().unwrap_or(480);
            let aspect = response["aspect"].as_str().unwrap_or("16:9");
            let audio = response["audio_coding"].as_str().unwrap_or("LPCM");
            let dur = format_duration_ms(response["duration_ms"].as_u64().unwrap_or(0));
            let sectors = response["total_vob_sectors"].as_u64().unwrap_or(0);
            let chapters = response["chapters"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            push_wrapped(
                &mut lines,
                format!(
                    "DVD-Video authoring: {verified_label}  ·  Volume: {vol}  ·  Title: {title}"
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Video: {w}x{h} ({aspect})  ·  Audio: {audio}  ·  Duration: {dur}  ·  VOB sectors: {sectors}  ·  Chapters: {}",
                    chapters.len()
                ),
            );
            if let Some(out) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output: {out}"));
            }
            if let Some(iso_out) = response
                .pointer("/iso/output")
                .and_then(OperationValue::as_str)
                .filter(|s| !s.is_empty())
            {
                push_wrapped(&mut lines, format!("ISO image: {iso_out}"));
            }
            for ch in chapters {
                let num = ch["chapter"].as_u64().unwrap_or(1);
                let ctitle = ch["title"].as_str().unwrap_or("Chapter");
                let start = format_duration_ms(ch["start_ms"].as_u64().unwrap_or(0));
                let first = ch["first_sector"].as_u64().unwrap_or(0);
                let last = ch["last_sector"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!("Chapter {num:02}: {ctitle}  ·  Start: {start}  ·  Sectors: {first}..{last}"),
                );
            }
        }
        "author_bdmv" => {
            let vol = response["volume_label"].as_str().unwrap_or("BDMV_DISC");
            let title = response["disc_title"].as_str().unwrap_or(vol);
            let vcod = response["video_coding"].as_str().unwrap_or("H.264");
            let acod = response["audio_coding"].as_str().unwrap_or("LPCM");
            let dur = format_duration_ms(response["duration_ms"].as_u64().unwrap_or(0));
            let pkts = response["m2ts_packet_count"].as_u64().unwrap_or(0);
            let m2ts_bytes = response["m2ts_bytes"].as_u64().unwrap_or(0);
            let chapters = response["chapters"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            push_wrapped(
                &mut lines,
                format!(
                    "Blu-ray BDMV authoring: {verified_label}  ·  Volume: {vol}  ·  Title: {title}"
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Video: {vcod}  ·  Audio: {acod}  ·  Duration: {dur}  ·  M2TS: {} ({pkts} packet(s))  ·  Chapters: {}",
                    format_byte_count(m2ts_bytes),
                    chapters.len()
                ),
            );
            if let Some(out) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output: {out}"));
            }
            if let Some(iso_out) = response
                .pointer("/iso/output")
                .and_then(OperationValue::as_str)
                .filter(|s| !s.is_empty())
            {
                push_wrapped(&mut lines, format!("ISO image: {iso_out}"));
            }
            for ch in chapters {
                let num = ch["chapter"].as_u64().unwrap_or(1);
                let ctitle = ch["title"].as_str().unwrap_or("Chapter");
                let start = format_duration_ms(ch["start_ms"].as_u64().unwrap_or(0));
                let pkt = ch["source_packet"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!("Chapter {num:02}: {ctitle}  ·  Start: {start}  ·  Packet: {pkt}"),
                );
            }
        }
        "author_cdda" => {
            let album = response["album_title"].as_str().unwrap_or("Audio CD");
            let perf = response["album_performer"].as_str().unwrap_or("Various");
            let frames = response["total_frames"].as_u64().unwrap_or(0);
            let bytes = response["total_bytes"].as_u64().unwrap_or(0);
            let dur = format_duration_ms(response["duration_ms"].as_u64().unwrap_or(0));
            let tracks = response["tracks"]
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            push_wrapped(
                &mut lines,
                format!(
                    "Audio CD-DA mastering: {verified_label}  ·  Album: {album}  ·  Performer: {perf}"
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Disc: {} ({frames} frame(s))  ·  Duration: {dur}  ·  Tracks: {}",
                    format_byte_count(bytes),
                    tracks.len()
                ),
            );
            if let Some(cue) = response["cue_path"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("CUE sheet: {cue}"));
            }
            if let Some(bin) = response["bin_path"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("PCM image: {bin}"));
            }
            if let Some(cdt) = response["cdt_path"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("CD-Text: {cdt}"));
            }
            if let Some(sha) = response["bin_sha256"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("BIN SHA-256: {sha}"));
            }
            for tr in tracks {
                let num = tr["track"].as_u64().unwrap_or(1);
                let title = tr["title"].as_str().unwrap_or("Track");
                let idx01 = tr["index01"].as_str().unwrap_or("00:00:00");
                let tframes = tr["frame_count"].as_u64().unwrap_or(0);
                let tbytes = tr["byte_len"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!(
                        "Track {num:02}: {title}  ·  Index 01: {idx01}  ·  {tframes} frame(s) ({})",
                        format_byte_count(tbytes)
                    ),
                );
            }
        }
        "author_mp3_cd" => {
            let album = response["album_title"].as_str().unwrap_or("MP3 CD");
            let perf = response["album_performer"].as_str().unwrap_or("Various");
            let kbps = response["bitrate_kbps"].as_u64().unwrap_or(192);
            let tcount = response["track_count"].as_u64().unwrap_or(0);
            let bytes = response["total_bytes"].as_u64().unwrap_or(0);
            let dur = format_duration_ms(response["duration_ms"].as_u64().unwrap_or(0));
            let pl = if response["playlist_written"].as_bool().unwrap_or(false) {
                "included"
            } else {
                "none"
            };
            push_wrapped(
                &mut lines,
                format!(
                    "MP3 CD authoring: {verified_label}  ·  Album: {album}  ·  Performer: {perf}"
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Disc: {tcount} track(s)  ·  Bitrate: {kbps} kbps  ·  Total: {}  ·  Duration: {dur}  ·  Playlist: {pl}",
                    format_byte_count(bytes)
                ),
            );
            if let Some(out) = response["output"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Output: {out}"));
            }
            if let Some(sha) = response
                .pointer("/iso/sha256")
                .and_then(OperationValue::as_str)
                .filter(|s| !s.is_empty())
            {
                push_wrapped(&mut lines, format!("SHA-256: {sha}"));
            }
            for tr in response["tracks"].as_array().into_iter().flatten() {
                let num = tr["track"].as_u64().unwrap_or(1);
                let dp = tr["disc_path"].as_str().unwrap_or("track.mp3");
                let tkbps = tr["bitrate_kbps"].as_u64().unwrap_or(kbps);
                let sr = tr["sample_rate"].as_u64().unwrap_or(44_100);
                let fc = tr["frame_count"].as_u64().unwrap_or(0);
                push_wrapped(
                    &mut lines,
                    format!("Track {num:02}: {dp}  ·  {tkbps} kbps @ {sr} Hz  ·  {fc} frame(s)"),
                );
            }
        }
        "verify" => {
            let fmt = response["format"].as_str().unwrap_or("disc");
            match fmt {
                "iso" => {
                    let sectors = response["total_sectors"].as_u64().unwrap_or(0);
                    let bytes = response["total_bytes"].as_u64().unwrap_or(0);
                    let sessions = response["session_count"].as_u64().unwrap_or(1);
                    let pvd = if response["has_iso9660_pvd"].as_bool().unwrap_or(false) {
                        "present"
                    } else {
                        "absent"
                    };
                    let avdp = if response["has_udf_avdp"].as_bool().unwrap_or(false) {
                        "present"
                    } else {
                        "absent"
                    };
                    let udf_nsr = response["udf_nsr"].as_str().unwrap_or("none");
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Disc verification (ISO/UDF): {verified_label}  ·  Sectors: {sectors} ({})  ·  Sessions: {sessions}",
                            format_byte_count(bytes)
                        ),
                    );
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Structures: ISO 9660 PVD: {pvd}  ·  UDF AVDP: {avdp} ({udf_nsr})  ·  Files: ISO {} / UDF {}",
                            response["iso_file_count"].as_u64().unwrap_or(0),
                            response["udf_file_count"].as_u64().unwrap_or(0)
                        ),
                    );
                    if let Some(p) = response["path"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("Path: {p}"));
                    }
                    if let Some(sha) = response["sha256"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("SHA-256: {sha}"));
                    }
                }
                "dvd_video" => {
                    let titles = response["title_count"].as_u64().unwrap_or(0);
                    let chapters = response["chapter_count"].as_u64().unwrap_or(0);
                    let nav = response["nav_pack_count"].as_u64().unwrap_or(0);
                    let sectors = response["title_vob_sectors"].as_u64().unwrap_or(0);
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Disc verification (DVD-Video): {verified_label}  ·  Titles: {titles}  ·  Chapters: {chapters}  ·  NAV packs: {nav}  ·  VOB sectors: {sectors}"
                        ),
                    );
                    if let Some(p) = response["path"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("Path: {p}"));
                    }
                }
                "bdmv" => {
                    let chapters = response["chapter_count"].as_u64().unwrap_or(0);
                    let pkts = response["m2ts_packet_count"].as_u64().unwrap_or(0);
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Disc verification (Blu-ray BDMV): {verified_label}  ·  Chapters: {chapters}  ·  M2TS packets: {pkts}"
                        ),
                    );
                    if let Some(p) = response["path"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("Path: {p}"));
                    }
                }
                "audio_cd" => {
                    let tracks = response["track_count"].as_u64().unwrap_or(0);
                    let frames = response["total_frames"].as_u64().unwrap_or(0);
                    let bytes = response["total_bytes"].as_u64().unwrap_or(0);
                    let cdt = response["cdt_packs_verified"].as_u64().unwrap_or(0);
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Disc verification (Audio CD-DA): {verified_label}  ·  Tracks: {tracks}  ·  Frames: {frames} ({})  ·  CD-Text packs: {cdt}",
                            format_byte_count(bytes)
                        ),
                    );
                    if let Some(cue) = response["cue_path"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("CUE sheet: {cue}"));
                    }
                    if let Some(sha) = response["bin_sha256"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("BIN SHA-256: {sha}"));
                    }
                }
                other => {
                    push_wrapped(
                        &mut lines,
                        format!("Disc verification ({other}): {verified_label}"),
                    );
                    if let Some(p) = response["path"].as_str().filter(|s| !s.is_empty()) {
                        push_wrapped(&mut lines, format!("Path: {p}"));
                    }
                }
            }
        }
        "burn_disc" | "burn_audio_cd" => {
            let mode = if action == "burn_audio_cd" {
                "Audio CD"
            } else {
                "data/video disc"
            };
            let dev = response["device"].as_str().unwrap_or("drive");
            let prof = response["profile"].as_str().unwrap_or("optical");
            let sectors = response["sectors_written"].as_u64().unwrap_or(0);
            let bytes = response["bytes_written"].as_u64().unwrap_or(0);
            let start_lba = response["start_lba"].as_u64().unwrap_or(0);
            let fin = if response["finalized"].as_bool().unwrap_or(false) {
                "finalized"
            } else {
                "open"
            };
            push_wrapped(
                &mut lines,
                format!(
                    "Optical burn ({mode}): {verified_label}  ·  Device: {dev}  ·  Profile: {prof}"
                ),
            );
            push_wrapped(
                &mut lines,
                format!(
                    "Written: {} ({sectors} sector(s) from LBA {start_lba})  ·  Session: {fin}",
                    format_byte_count(bytes)
                ),
            );
            if let Some(sha) = response["image_sha256"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Image SHA-256: {sha}"));
            }
        }
        other => {
            push_wrapped(
                &mut lines,
                format!("Disc mastering ({other}): {verified_label}"),
            );
            if let Some(out) = response["output"]
                .as_str()
                .or_else(|| response["path"].as_str())
                .filter(|s| !s.is_empty())
            {
                push_wrapped(&mut lines, format!("Output: {out}"));
            }
        }
    }
    lines
}

fn format_autopilot_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let recipe = |lines: &mut Vec<String>, plan: &OperationValue| {
        let Some(format) = plan["output_format"].as_str() else { return };
        let mut parts = vec![format.to_ascii_uppercase()];
        for key in ["video_codec", "rate_control", "frame_rate", "encoder", "chaptering"] {
            if let Some(value) = plan[key].as_str().filter(|v| *v != "none" && *v != "audio") {
                parts.push(match key {
                    "frame_rate" => format!("{value} fps"),
                    "chaptering" => format!("{value} chapters"),
                    _ => value.replace('_', " "),
                });
            }
        }
        for (key, label) in [("crf", "CRF"), ("cqp", "QP"),
            ("target_bitrate_kbps", "Target kbps"), ("max_bitrate_kbps", "Peak kbps"),
            ("audio_resync_ms", "Audio offset (ms)"), ("audio_speed_ratio", "Speed")]
        {
            if plan[key].is_number() {
                parts.push(format!("{label} {}", plan[key]));
            }
        }
        push_wrapped(lines, parts.join("  ·  "));
    };
    let peer = match (response["peer_access"].as_bool(), response["peer_ready"].as_bool()) {
        (Some(false), _) => "Peer access off",
        (_, Some(true)) => "Peer ready",
        _ => "Peer unavailable",
    };
    let compute_summary = |resp: &OperationValue| -> Option<String> {
        let comp = resp.get("compute").filter(|v| v.is_object())?;
        let cores = comp["cpu_cores"].as_u64().unwrap_or(1);
        let workers = comp["worker_threads"]
            .as_u64()
            .or_else(|| comp["workers_used"].as_u64())
            .unwrap_or(cores);
        let accel = comp["accelerator_selected"].as_str().unwrap_or("cpu");
        let policy = comp["memory_policy"].as_str().unwrap_or("standard");
        Some(format!(
            "Compute: {workers}/{cores} CPU workers  ·  accelerator {accel}  ·  policy {policy}"
        ))
    };
    match response["action"].as_str() {
        Some("status") => {
            let count = response["filed"].as_u64().unwrap_or(0);
            let pending = response["pending_proposals"]
                .as_array()
                .map_or(0, Vec::len);
            let artifacts = response["executed_artifacts"]
                .as_array()
                .map_or(0, Vec::len);
            lines.push(format!(
                "Filed: {count}  ·  Pending proposals: {pending}  ·  Verified outputs: {artifacts}  ·  {peer}"
            ));
            if let Some(comp_line) = compute_summary(response) {
                push_wrapped(&mut lines, comp_line);
            }
            if let Some(root) = response["library_root"].as_str() {
                push_wrapped(&mut lines, format!("Library: {root}"));
            }
            for item in response["pending_proposals"].as_array().into_iter().flatten() {
                if let (Some(pid), Some(subject)) = (
                    item["proposal_id"].as_str(),
                    item["subject"].as_str(),
                ) {
                    push_wrapped(&mut lines, format!("Pending: {subject} ({pid})"));
                    recipe(&mut lines, &item["plan"]);
                }
            }
            for item in response["plans_in_force"].as_array().into_iter().flatten() {
                if let (Some(subject), Some(target), Some(tier)) = (
                    item["subject"].as_str(),
                    item["plan"]["target"].as_str(),
                    item["plan"]["tier"].as_str(),
                ) {
                    let fmt = item["plan"]["output_format"].as_str().unwrap_or("mp4");
                    push_wrapped(&mut lines, format!("{subject}  ·  {tier} {target} ({fmt})"));
                }
            }
        }
        Some("propose" | "accept" | "execute" | "plan" | "undo") => {
            if let Some(receipt) = response["receipt"].as_str() {
                push_wrapped(&mut lines, receipt);
            }
            recipe(&mut lines, &response["plan"]);
            if let Some(status) = response["status"].as_str() {
                let source = response["source"].as_str().unwrap_or("deterministic");
                push_wrapped(
                    &mut lines,
                    format!("Status: {status}  ·  Decision: {source}  ·  {peer}"),
                );
            } else if let Some(source) = response["source"].as_str() {
                lines.push(format!("Decision: {source}  ·  {peer}"));
            }
            if let Some(pid) = response["proposal_id"].as_str().filter(|s| !s.is_empty()) {
                push_wrapped(&mut lines, format!("Proposal: {pid}"));
            }
            if let Some(changes) = response["changes"].as_array().filter(|c| !c.is_empty()) {
                let summary = changes
                    .iter()
                    .filter_map(|c| Some(format!("{} -> {}", c["field"].as_str()?, c["proposed"])))
                    .collect::<Vec<_>>()
                    .join(", ");
                if !summary.is_empty() {
                    push_wrapped(&mut lines, format!("Changes: {summary}"));
                }
            }
            if let Some(comp_line) = compute_summary(response) {
                push_wrapped(&mut lines, comp_line);
            }
            if let Some(exec) = response.get("execution").filter(|v| v.is_object()) {
                if let Some(out) = exec["output_path"].as_str() {
                    let bytes = exec["bytes"].as_u64().unwrap_or(0);
                    let verified = if exec["verified"] == true { "verified" } else { "unverified" };
                    push_wrapped(&mut lines, format!("Output ({verified}, {bytes} bytes): {out}"));
                }
                if let Some(sha) = exec["sha256"].as_str() {
                    push_wrapped(&mut lines, format!("SHA-256: {sha}"));
                }
                if let Some(summary) = exec["summary"].as_str().filter(|s| !s.is_empty()) {
                    push_wrapped(&mut lines, format!("Pipeline: {summary}"));
                }
            }
            for (key, label) in [
                ("destination", "Folder"),
                ("decision_document", "Decision"),
                ("proposal_document", "Proposal file"),
                ("removed", "Removed"),
                ("fallback", "Fallback"),
                ("learned_basis", "Learned history"),
                ("journal_error", "Warning"),
                ("document_error", "Warning"),
                ("folder_error", "Warning"),
            ] {
                if let Some(text) = response[key].as_str() {
                    push_wrapped(&mut lines, format!("{label}: {text}"));
                }
            }
            if let Some(folder) = response["restored"]["destination"].as_str() {
                push_wrapped(&mut lines, format!("Previous plan: {folder}"));
            }
        }
        _ => {}
    }
    lines
}

fn viewport_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let area = response.get("viewport").unwrap_or(&response["picture"]);
    let action = response["action"].as_str().unwrap_or_default();
    lines.push(format!("Preview · {action} · {} × {} px", area["width"], area["height"]));
    if let Some(media) = response.get("media") {
        let container = media["container"].as_str().unwrap_or_default().to_uppercase();
        let codec = media["codec"].as_str().unwrap_or_default();
        let depth = media["bit_depth"].as_u64().unwrap_or(8);
        let tc = media["timecode"].as_str().unwrap_or("00:00:00:00");
        let frames = media["frame_count"].as_u64().unwrap_or(1);
        let idx = media["frame_index"].as_u64().unwrap_or(0);
        lines.push(format!("{container} ({codec}, {depth}-bit) · frame {}/{frames} · {tc}", idx + 1));
    }
    if let Some(color) = response.get("color") {
        let space = color["space"].as_str().unwrap_or("srgb");
        let transfer = color["transfer"].as_str().unwrap_or("srgb");
        let range = color["range"].as_str().unwrap_or("full");
        let hdr = if color["hdr"].as_bool().unwrap_or(false) { "HDR" } else { "SDR" };
        let tm = color["tone_map"].as_str().unwrap_or("none");
        lines.push(format!("Colour · {hdr} {space}/{transfer} ({range}) · tone map {tm}"));
    }
    if let Some(framing) = response.get("framing") {
        let pan = &framing["pan"];
        let resampler = framing["resampler"].as_str().unwrap_or("lanczos");
        lines.push(format!("{} · {}% zoom · pan {}, {} px · {resampler}",
            framing["fit"].as_str().unwrap_or_default(), framing["zoom"], pan["x"], pan["y"]));
    }
    if let Some(mae) = response["metrics"]["mae"].as_f64() {
        let psnr = match response["metrics"]["psnr_db"].as_f64() {
            Some(value) => format!("{value:.2} dB"),
            None if mae == 0.0 => "identical".to_owned(),
            None => "unavailable".to_owned(),
        };
        let ssim = response["metrics"]["ssim"]
            .as_f64()
            .map(|s| format!(" · SSIM {s:.4}"))
            .unwrap_or_default();
        lines.push(format!("{} at {} px · MAE {mae:.3} · PSNR {psnr}{ssim}",
            response["compare_mode"].as_str().unwrap_or_default(), response["split"]["x"]));
    }
    if let Some(scopes) = response.get("scopes") {
        let wf = &scopes["waveform"]["statistics"];
        let vs = &scopes["vectorscope"];
        if let (Some(lo), Some(hi), Some(hue)) = (
            wf["low_ire"].as_f64(),
            wf["high_ire"].as_f64(),
            vs["dominant_hue_deg"].as_f64(),
        ) {
            lines.push(format!(
                "Scopes · 16-bit luma {lo:.1}–{hi:.1} IRE · hue {hue:.1}° · excursions {}",
                vs["gamut_excursions"].as_u64().unwrap_or(0)
            ));
        }
    }
    if let Some(exec) = response.get("execution") {
        let sel = exec["selected"].as_str().unwrap_or("cpu");
        let workers = exec["workers"].as_u64().unwrap_or(1);
        let us = exec["elapsed_us"].as_u64().unwrap_or(0);
        lines.push(format!("Compute · {sel} · {workers} workers · {us} µs"));
    }
    if let Some(path) = response["output"].as_str() {
        push_wrapped(&mut lines, format!("Output · {path}"));
    }
    if let Some(guides) = response.get("guides").or_else(|| response.get("safe_guides")) {
        if guides["title_safe"].is_object() {
            let mut rectangle = |label: &str, rect: &OperationValue| {
                lines.push(format!("{label} · {} × {} at {}, {}",
                    rect["width"], rect["height"], rect["x"], rect["y"]));
            };
            rectangle("Title safe", &guides["title_safe"]);
            rectangle("Action safe", &guides["action_safe"]);
            if action == "guides" {
                rectangle("16:9 matte", &guides["mattes"]["sixteen_by_nine"]);
                rectangle("4:3 matte", &guides["mattes"]["four_by_three"]);
                lines.push(format!("Thirds · vertical {} and {} · horizontal {} and {}",
                    guides["thirds"]["vertical"][0], guides["thirds"]["vertical"][1],
                    guides["thirds"]["horizontal"][0], guides["thirds"]["horizontal"][1]));
                lines.push(format!("Crosshair · {}, {}", guides["crosshair"]["x"], guides["crosshair"]["y"]));
            }
        }
    }
    lines
}

fn audio_session_pid(session: &OperationValue) -> Option<u32> {
    u32::try_from(session["pid"].as_u64()?).ok().filter(|pid| *pid > 0)
}

fn audio_session_choices(sessions: &[OperationValue]) -> impl Iterator<Item = (usize, Option<usize>)> + '_ {
    sessions.iter().enumerate().flat_map(|(index, session)| {
        let windows = session["windows"].as_array().into_iter().flatten()
            .enumerate().filter_map(move |(n, window)| {
                window["window"].as_str().filter(|s| !s.is_empty()).map(|_| (index, Some(n)))
            });
        std::iter::once((index, None)).chain(windows)
    })
}

fn audio_session_label(session: &OperationValue) -> String {
    let pid = audio_session_pid(session)
        .map(|pid| format!("PID {pid}"))
        .unwrap_or_else(|| "PID unavailable".to_owned());
    let name = session["name"].as_str().unwrap_or("Unknown application");
    let mut line = format!("{pid}  ·  {name}");
    for key in ["window", "executable", "detail"] {
        if let Some(detail) = session[key].as_str().filter(|s| !s.is_empty() && *s != name) {
            line.push_str(&format!("  ·  {detail}"));
        }
    }
    if let Some(rate) = session["sample_rate"].as_u64().filter(|&r| r > 0) {
        line.push_str(&format!("  ·  {rate} Hz"));
    }
    if let Some(ch) = session["channels"].as_u64().filter(|&c| c > 0) {
        let layout = session["channel_layout"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| s.replace('_', " "))
            .unwrap_or_else(|| format!("{ch}ch"));
        line.push_str(&format!("  ·  {layout} ({ch}ch)"));
    }
    if let Some(node) = session["node_id"].as_u64() {
        line.push_str(&format!("  ·  node {node}"));
    }
    line
}

fn audio_track_label(track: &OperationValue) -> String {
    let mut parts = Vec::new();
    if let Some(label) = track["label"].as_str().filter(|s| !s.is_empty()) {
        parts.push(label.to_owned());
    }
    if let Some(pid) = track["pid"].as_u64() {
        parts.push(format!("PID {pid}"));
    }
    if let Some(mode) = track["mode"].as_str() {
        parts.push(mode.replace('_', " "));
    }
    if let Some(format) = track["format"].as_str() {
        parts.push(format.to_ascii_uppercase());
        if format == "aac" {
            if let Some(rate) = track["bitrate_kbps"].as_u64() {
                parts.push(format!("{rate} kbps"));
            }
        } else if let Some(depth) = track["bit_depth"].as_u64() {
            parts.push(format!("{depth}-bit"));
        }
    }
    if let Some(sr) = track["sample_rate"].as_u64().filter(|&r| r > 0) {
        parts.push(format!("{sr} Hz"));
    }
    if let Some(ch) = track["channels"].as_u64().filter(|&c| c > 0) {
        let layout = track["channel_layout"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(|s| s.replace('_', " "))
            .unwrap_or_else(|| format!("{ch}ch"));
        parts.push(format!("{layout} ({ch}ch)"));
    }
    parts.join("  ·  ")
}

fn audio_recording_lines(lines: &mut Vec<String>, track: &OperationValue) {
    let mut line = format!("Recording  ·  {}", audio_track_label(track));
    if let Some(output) = track["output"].as_str() {
        line.push_str(&format!("  ·  {output}"));
    }
    if let Some(frames) = track["frames_captured"].as_u64() {
        line.push_str(&format!("  ·  {frames} frame(s) captured"));
    }
    if let Some(elapsed) = track["elapsed_ms"].as_u64() {
        line.push_str(&format!("  ·  {:.1}s elapsed", elapsed as f64 / 1000.0));
    }
    if track["muted_speakers"].as_bool().unwrap_or(false) {
        line.push_str("  ·  speakers muted");
    }
    if track["attached"] == false {
        line.push_str("  ·  waiting for application audio");
    }
    push_wrapped(lines, line);
}

fn format_per_app_audio_lines(response: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let tracks = response["tracks"].as_array().map(Vec::as_slice)
        .filter(|rows| !rows.is_empty()).unwrap_or_else(|| std::slice::from_ref(response));
    for track in tracks {
        audio_track_lines(&mut lines, track);
    }
    lines
}

fn audio_track_lines(lines: &mut Vec<String>, response: &OperationValue) {
    match response["status"].as_str().unwrap_or("") {
        "ok" => {
            let Some(sessions) = response["sessions"].as_array() else { return };
            let count = sessions.len();
            push_wrapped(
                lines,
                format!("{count} audio-producing process{} reported", if count == 1 { "" } else { "es" }),
            );
            for session in sessions {
                push_wrapped(lines, audio_session_label(session));
            }
        }
        "recording" => audio_recording_lines(lines, response),
        "stopped" => {
            let output = response["output"].as_str().unwrap_or("");
            let frames = response["frames"].as_u64().unwrap_or(0);
            let duration = response["duration_seconds"].as_f64().unwrap_or(0.0);
            let bytes = response["bytes"].as_u64().unwrap_or(0);
            push_wrapped(lines, format!("Recording stopped  ·  {}", audio_track_label(response)));
            push_wrapped(lines, output);
            push_wrapped(
                lines,
                format!(
                    "{frames} frame(s)  ·  {duration:.3}s  ·  {}",
                    format_bytes_human(bytes)
                ),
            );
            if response["interrupted"].as_bool().unwrap_or(false) {
                push_wrapped(
                    lines,
                    "The recording was cut short by an interrupt signal.".to_owned(),
                );
            }
            if response["mute_held_by_other_track"] == true {
                push_wrapped(lines, "Another recording still has the speakers muted.");
            } else if response["muted_speakers"].as_bool().unwrap_or(false) {
                push_wrapped(
                    lines,
                    "Speakers restored to their previous mute state.".to_owned(),
                );
            }
        }
        "idle" => push_wrapped(lines, "No matching per-app audio recording is active."),
        _ => {}
    }
}
fn format_remote_lines(report: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    if report["action"] == "keymap" {
        for (alias, button) in report["keymap"].as_object().into_iter().flatten() {
            if let Some(target) = button.as_str() {
                push_wrapped(&mut lines, format!("{alias}  →  {target}"));
            }
        }
        return lines;
    }
    if report["action"] == "window" {
        let open = report["window_open"] == true;
        lines.push(format!(
            "Remote window: {}  ·  Actions dispatched {}",
            if open { "Open" } else { "Closed" },
            report["actions_dispatched"].as_u64().unwrap_or(0)
        ));
        if let Some(src) = report["source"].as_str() {
            push_wrapped(&mut lines, format!("Source: {src}"));
        }
        if let Some(digest) = report["frame_digest"].as_str() {
            lines.push(format!(
                "Picture {}×{}  ·  {}",
                report["frame_width"].as_u64().unwrap_or(0),
                report["frame_height"].as_u64().unwrap_or(0),
                &digest[..digest.len().min(20)]
            ));
        }
        return lines;
    }
    let pb = &report["playback"];
    let state = if report["menu_open"] == true {
        if report["menu_domain"] == "popup_menu" {
            "Pop-up menu"
        } else {
            "Title menu"
        }
    } else if report["paused"] == true {
        "Paused"
    } else if pb["media_backed"] == true {
        "Playing"
    } else {
        "In title (metadata)"
    };
    let position = report["position_ms"].as_u64().unwrap_or_default();
    lines.push(format!(
        "{state}  ·  Title {} of {}  ·  Chapter {}  ·  {}.{:03}",
        report["current_title"], report["title_count"], report["current_chapter"],
        format_duration_ms(position), position % 1000
    ));
    let track = |key: &str| match report[key].as_u64() {
        Some(0) | None => "off".to_owned(),
        Some(n) => n.to_string(),
    };
    lines.push(format!(
        "Angle {}  ·  Audio {}  ·  Subtitles {}  ·  Repeat delay {} ms",
        report["current_angle"], track("current_audio"), track("current_subtitle"),
        report["repeat_delay_ms"]
    ));
    if pb["media_backed"] == true {
        let codec = pb["video_codec"].as_str().unwrap_or("video");
        let w = pb["width"].as_u64().unwrap_or(0);
        let h = pb["height"].as_u64().unwrap_or(0);
        let frames = pb["frames_decoded"].as_u64().unwrap_or(0);
        let src_kind = pb["source_kind"].as_str().unwrap_or("directory");
        let audio_info = pb["audio_codec"]
            .as_str()
            .map(|c| format!("  ·  {c} {} smp", pb["audio_samples_decoded"].as_u64().unwrap_or(0)))
            .unwrap_or_default();
        lines.push(format!(
            "Engine {codec} {w}×{h} ({frames} frames){audio_info}  ·  {src_kind}"
        ));
    } else if let Some(note) = pb["media_note"].as_str() {
        push_wrapped(&mut lines, format!("Playback: {note}"));
    }
    for warning in report["warnings"].as_array().into_iter().flatten() {
        if let Some(message) = warning["message"].as_str() {
            push_wrapped(&mut lines, message);
        }
    }
    for title in report["titles"].as_array().into_iter().flatten() {
        let languages = title["audio_tracks"].as_array().into_iter().flatten()
            .filter_map(|track| track["language"].as_str()).collect::<Vec<_>>();
        push_wrapped(&mut lines, format!(
            "Title {}  ·  {} chapters  ·  {} angles  ·  Audio {}  ·  {} subtitle tracks",
            title["title"], title["chapters"], title["angles"],
            if languages.is_empty() { "none".into() } else { languages.join(", ") },
            title["subtitle_tracks"]
        ));
    }
    lines
}
fn operation_result_lines(
    kind: &str,
    response: Option<&OperationValue>,
    raw_result: &str,
) -> Option<(Vec<String>, &'static str)> {
    if let Some(resp) = response {
        if kind == "spherical_video" {
            let layout = if resp["effective"].is_object() { &resp["effective"] } else { resp };
            let projection = match resp["action"].as_str() {
                Some("preview" | "still" | "reframe") => "Rectilinear view".to_owned(),
                _ => format!("{}    {}", layout["projection"].as_str().unwrap_or_default().replace('_', " "),
                    layout["stereo"].as_str().unwrap_or_default().replace('_', " ")),
            };
            let mut lines = vec![
                format!("{} × {} pixels    {} frames    {}/{} fps",resp["width"],resp["height"],resp["frames"],resp["fps_num"],resp["fps_den"]),
                projection,
            ];
            if let Some(count) = resp["audio_tracks"].as_u64() { lines.push(format!("{count} audio tracks")); }
            if let Some(n) = resp["render_threads"].as_u64() { lines.push(format!("{n} render threads")); }
            if let Some(rate) = resp["bitrate_kbps"].as_u64() { lines.push(format!("Target {rate} kbps")); }
            if let Some(file) = resp["output"].as_str() { lines.push(file.to_owned()); }
            return Some((lines, "Page"));
        }
        if kind == "autopilot" {
            let lines = format_autopilot_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "preview_viewport" {
            return Some((viewport_lines(resp), "Details"));
        }
        if kind == "time_remap" {
            let mut lines = Vec::new();
            if let Some(frames) = resp["video_frames"].as_u64() {
                lines.push(format!("{frames} video frames   ·   {} × {} pixels", resp["width"], resp["height"]));
            }
            if let Some(frames) = resp["audio_frames"].as_u64().or_else(|| resp["frames"].as_u64()) {
                let tracks = resp["audio_tracks"].as_u64().unwrap_or_default();
                let unit = if tracks == 1 { "track" } else { "tracks" };
                lines.push(format!("{frames} audio frames   ·   {tracks} {unit}"));
            }
            if let Some(rate) = resp["sample_rate"].as_u64() {
                lines.push(format!("{rate} Hz   ·   {} channels", resp["channels"]));
            }
            if let Some(output) = resp["output"].as_str() {
                lines.push(format!("Output   {output}"));
            }
            return Some((lines, "Details"));
        }
        if kind == "alpha_channel_export" {
            let lines = format_alpha_channel_export_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "webp_sequence" {
            let lines = format_webp_sequence_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Pictures"));
            }
        }
        if kind == "dvd_remote" {
            return Some((format_remote_lines(resp), "Disc"));
        }
        if kind == "photo_slideshow" {
            let mut lines = vec![format!("{} {}   ·   {:.2} seconds   ·   {} × {}   ·   {}",
                resp["images"], if resp["images"] == 1 { "photo" } else { "photos" },
                resp["duration_ms"].as_u64().unwrap_or(0) as f64 / 1000.,
                resp["width"], resp["height"],
                if resp["audio_tracks"] == 1 { "With soundtrack" } else { "Silent" })];
            push_wrapped(&mut lines, format!("Saved to {}", resp["output"].as_str().unwrap_or_default()));
            return Some((lines, "Movie"));
        }
        if kind == "render_queue" && resp["jobs"].is_array() {
            return Some((crate::queue_widgets::render_lines(resp), "Jobs"));
        }
        if kind == "disc_mastering" {
            let lines = format_disc_mastering_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "library_catalog" {
            let lines = format_library_catalog_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "per_app_audio" {
            let lines = format_per_app_audio_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "layout_scaling" {
            let lines = format_layout_scaling_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "disc_identify" {
            let lines = format_disc_identify_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "drive_watch" {
            let lines = format_drive_watch_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Events"));
            }
        }
        if kind == "replay_save" {
            let lines = format_replay_save_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "hw_encoder_tuning" {
            let lines = format_hw_encoder_tuning_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "crash_safe_recover" {
            let lines = format_crash_safe_recover_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "recording_recovery_prompt" {
            let lines = format_recording_recovery_prompt_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "radio_recorder" {
            let lines = format_radio_recorder_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "podcast_manager" {
            let lines = format_podcast_manager_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "workload_scheduler" {
            let lines = format_workload_scheduler_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "whep_studio" {
            let lines = format_whep_studio_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "radio_podcast" && matches!(resp["action"].as_str(), Some("status" | "record_station" | "podcast_refresh")) {
            let mut lines = Vec::new();
            let act = resp["action"].as_str().unwrap_or("status");
            match act {
                "status" => {
                    lines.push(format!(
                        "Radio & Podcasts: {} stations, {} wishlists, {} schedules, {} podcasts",
                        resp["station_count"].as_u64().unwrap_or(0),
                        resp["wishlist_count"].as_u64().unwrap_or(0),
                        resp["schedule_count"].as_u64().unwrap_or(0),
                        resp["podcast_count"].as_u64().unwrap_or(0),
                    ));
                }
                "record_station" => {
                    lines.push(format!(
                        "Recorded {} track(s) from {} ({} wishlist match(es))",
                        resp["track_count"].as_u64().unwrap_or(0),
                        resp["station_name"].as_str().unwrap_or("station"),
                        resp["wishlist_match_count"].as_u64().unwrap_or(0),
                    ));
                }
                "podcast_refresh" => {
                    lines.push(format!(
                        "Refreshed {} podcast(s); auto-saved {} episode(s)",
                        resp["refreshed_count"].as_u64().unwrap_or(0),
                        resp["total_auto_saved"].as_u64().unwrap_or(0),
                    ));
                }
                _ => {
                    lines.push(format!("Radio & Podcasts ({act}) completed"));
                }
            }
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "broadcast_capture" {
            let lines = format_broadcast_capture_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "studio_status" {
            let lines = format_studio_status_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "accel_kernels" {
            let lines = format_accel_kernels_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "codec_widgets" {
            let lines = format_codec_widgets_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Rows"));
            }
        }
        if kind == "output_projector" {
            let lines = format_output_projector_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "audio_track_splitter" {
            let lines = format_audio_track_splitter_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "cd_rip" {
            let lines = format_cd_rip_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "premiere_ingest" {
            let lines = format_premiere_ingest_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "vhs_calibration" {
            let lines = format_vhs_calibration_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "vhs_restore" {
            let lines = format_vhs_restore_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "legacy_intake" {
            let lines = format_legacy_intake_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "radio_podcast" {
            let lines = format_radio_podcast_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "restore_presets" {
            let lines = format_restore_presets_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Presets"));
            }
        }
        if kind == "recording_pause" {
            let lines = format_recording_pause_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "color_scopes" {
            let lines = format_color_scopes_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Scopes"));
            }
        }
        if kind == "clip_color_match" {
            let lines = format_clip_color_match_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Match"));
            }
        }
        if kind == "video_stabilizer" {
            let lines = format_video_stabilizer_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "streaming_outputs" {
            let lines = format_streaming_outputs_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "transport_rist" {
            let lines = format_transport_rist_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Transport"));
            }
        }
        if kind == "stream_health" {
            let lines = format_stream_health_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "jpeg2000" {
            let lines = format_jpeg2000_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Readout"));
            }
        }
        if kind == "live_chapter_markers" {
            let lines = format_live_chapter_marker_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "scene_collections" {
            let lines = format_scene_collections_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Results"));
            }
        }
        if matches!(kind, "audio_loudness" | "audio_mastering" | "audio_route") {
            let lines = format_audio_operation_lines(kind, resp);
            if !lines.is_empty() {
                return Some((lines, "Tracks"));
            }
        }
        if kind == "captions" {
            let lines = format_captions_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "timecode_slate" {
            let lines = format_timecode_slate_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if kind == "render_delay" {
            let lines = format_render_delay_lines(resp);
            if !lines.is_empty() {
                return Some((lines, "Details"));
            }
        }
        if resp
            .pointer("/widget/lines")
            .is_some_and(OperationValue::is_array)
        {
            let mut lines = Vec::new();
            if let Some(path) = resp["path"]
                .as_str()
                .or_else(|| resp["root"].as_str())
                .filter(|s| !s.is_empty())
            {
                push_wrapped(&mut lines, format!("Source: {path}"));
            }
            for line in crate::drive_widgets::render_lines(resp) {
                push_wrapped(&mut lines, line);
            }
            return Some((lines, "Lines"));
        }
    }
    if let Some(err) = raw_result.strip_prefix("Error: ") {
        if kind == "jpeg2000" {
            let view = crate::jpeg2000_widgets::Jpeg2000WidgetView::from_error(err);
            let mut lines = Vec::new();
            for line in view.render_lines() {
                push_wrapped(&mut lines, line);
            }
            return Some((lines, "Readout"));
        }
        if kind == "drive_health" {
            let (cond, detail) = if let Some(rest) = err.strip_prefix("Drive health unavailable: ") {
                ("unavailable", rest)
            } else if let Some(rest) = err.strip_prefix("Drive health unmeasured: ") {
                ("unmeasured", rest)
            } else {
                ("unavailable", err)
            };
            let mut lines = vec![format!("Condition: {cond}.")];
            push_wrapped(&mut lines, format!("Fault: {detail}"));
            return Some((lines, "Details"));
        }
        if matches!(
            kind,
            "disc_identify"
                | "drive_watch"
                | "replay_save"
                | "crash_safe_recover"
                | "recording_recovery_prompt"
                | "radio_recorder"
                | "podcast_manager"
                | "studio_status"
                | "hw_encoder_tuning"
                | "workload_scheduler"
                | "accel_kernels"
                | "codec_widgets"
                | "autopilot"
                | "library_catalog"
                | "preview_viewport"
                | "per_app_audio"
                | "photo_slideshow"
                | "output_projector"
                | "audio_track_splitter"
                | "cd_rip"
                | "radio_recorder"
                | "radio_hub"
                | "podcast_hub"
                | "audiobook_hub"
                | "layout_scaling"
                | "vhs_calibration"
                | "vhs_restore"
                | "legacy_intake"
                | "radio_podcast"
                | "restore_presets"
                | "color_scopes"
                | "clip_color_match"
                | "video_stabilizer"
                | "timecode_slate"
                | "render_delay"
                | "streaming_outputs"
                | "transport_rist"
                | "stream_health"
                | "jpeg2000"
                | "recording_pause"
                | "scene_collections"
                | "audio_loudness"
                | "audio_mastering"
                | "audio_route"
                | "disc_mastering"
                | "premiere_ingest"
        ) {
            let mut lines = Vec::new();
            push_wrapped(&mut lines, format!("Error: {err}"));
            return Some((lines, "Details"));
        }
    }
    if kind == "jpeg2000" && response.is_none() && raw_result.is_empty() {
        let view = crate::jpeg2000_widgets::Jpeg2000WidgetView::from_config(
            &crate::jpeg2000::Jpeg2000Config::default(),
        );
        let mut lines = Vec::new();
        for line in view.render_lines() {
            push_wrapped(&mut lines, line);
        }
        return Some((lines, "Readout"));
    }
    None
}

fn format_audio_operation_lines(kind: &str, resp: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let fmt = resp["format"]
        .as_str()
        .unwrap_or("wav")
        .to_ascii_uppercase();
    let tracks = resp["audio_tracks"].as_u64().unwrap_or(1);
    let ch = resp["channels"].as_u64().unwrap_or(2);
    let sr = resp["sample_rate"].as_u64().unwrap_or(48_000);
    let frames = resp["frames"].as_u64().unwrap_or(0);
    let detail = &resp["detail"];
    let title = match kind {
        "audio_loudness" => "Audio loudness",
        "audio_mastering" => "Audio mastering",
        _ => "Audio routing",
    };
    push_wrapped(
        &mut lines,
        format!("{title}: {fmt}  ·  {ch} ch @ {sr} Hz  ·  {frames} frames  ·  {tracks} track(s)"),
    );
    if let Some(out) = resp["output"].as_str().filter(|s| !s.is_empty()) {
        push_wrapped(&mut lines, format!("Output: {out}"));
    }
    if resp["video_preserved"].as_bool() == Some(true) {
        push_wrapped(&mut lines, "Video stream: preserved".to_owned());
    }
    if kind == "audio_route" {
        if let Some(out_lufs) = detail["output_lufs"].as_f64() {
            let lim = detail["output_limiter_reduction_db"].as_f64().unwrap_or(0.0);
            push_wrapped(
                &mut lines,
                format!("Program loudness: {out_lufs:.2} LUFS  ·  Limiter reduction: {lim:.2} dB"),
            );
        }
        if let Some(buses) = detail["buses"].as_array() {
            for bus in buses {
                let name = bus["name"].as_str().unwrap_or("bus");
                let bch = bus["channels"].as_u64().unwrap_or(2);
                let lufs = bus["loudness_lufs"]
                    .as_f64()
                    .map(|v| format!("{v:.2} LUFS"))
                    .unwrap_or_else(|| "silent".to_owned());
                push_wrapped(&mut lines, format!("Bus {name} ({bch} ch): {lufs}"));
            }
        }
    } else {
        let before = detail["measured_lufs"]
            .as_f64()
            .map(|v| format!("{v:.2} LUFS"))
            .unwrap_or_else(|| "—".to_owned());
        let after = detail["output_lufs"]
            .as_f64()
            .map(|v| format!("{v:.2} LUFS"))
            .unwrap_or_else(|| "—".to_owned());
        let gain = detail["applied_gain_db"].as_f64().unwrap_or(0.0);
        let tp = detail["true_peak_after_dbtp"].as_f64().unwrap_or(0.0);
        push_wrapped(
            &mut lines,
            format!("Loudness: {before} -> {after}  ·  Gain: {gain:+.2} dB  ·  True peak: {tp:.2} dBTP"),
        );
    }
    lines
}

fn operation_names() -> Vec<&'static str> {
    let controls = operation_widget()["controls"]
        .as_object()
        .expect("Operation fields");
    let primary = crate::studio_viewport::operations_page()["layout"]["primary"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(OperationValue::as_str)
        .filter(|key| controls.contains_key(*key))
        .collect::<Vec<_>>();
    primary
        .iter()
        .copied()
        .chain(
            controls
                .keys()
                .map(String::as_str)
                .filter(|key| !primary.contains(key)),
        )
        .collect()
}

struct OperationPanel {
    kind: &'static str,
    last_remote_key: Option<(usize, Instant)>,
    remote_repeat_ms: u64,
    action: &'static str,
    action_explicit: bool,
    role: &'static str,
    source: String,
    output: String,
    bind: String,
    peer: String,
    id: String,
    workers: String,
    bitrate: String,
    height: String,
    timeout: String,
    fields: BTreeMap<String, String>,
    remap_defaults: OperationValue,
    clip_defaults: OperationValue,
    bool_defaults: BTreeMap<String, bool>,
    configured_bools: BTreeSet<String>,
    steps: Vec<OperationValue>,
    selected_step: usize,
    steps_page: usize,
    list_page: usize,
    rows: BTreeMap<String, Vec<OperationValue>>,
    list: Option<String>,
    queue_updates: Option<Receiver<Result<OperationValue, String>>>,
    job_page: usize,
    choices_page: usize,
    field_page: usize,
    dynamic_editing: String,
    editing: &'static str,
    result: String,
    last_response: Option<OperationValue>,
    next_queue_poll: Instant,
    running: bool,
    refreshing: bool,
    preview: Option<PathBuf>,
    picture_result: Option<Receiver<OperationFrame>>,
    picture_frame: Option<OperationFrame>,
    picture_open: bool,
    menu_result: Option<Receiver<MenuFrame>>,
    menu_frame: Option<MenuFrame>,
    menu_open: bool,
    preview_bundle_rx: Option<Receiver<OperationPreviewBundle>>,
    preview_view: crate::preview_viewport::PreviewView,
    preview_before: Option<disc_library::preview_media_io::LeasedU32>,
    preview_after: Option<disc_library::preview_media_io::LeasedU32>,
    preview_rendered: Option<disc_library::preview_media_io::LeasedU32>,
    preview_source: Option<PathBuf>,
    preview_request: Option<OperationValue>,
    preview_base_frames: (u64, u64),
    preview_frame_counts: (u64, u64),
    preview_meta: String,
    color_frames: Option<(MenuFrame, MenuFrame)>,
    color_view: bool,
    color_preview_rx: Option<Receiver<Result<(MenuFrame, MenuFrame), String>>>,
    color_preview_key: String,
    color_preview_pending: String,
    color_preview_error: String,
    previewing: bool,
    receiver: Option<Receiver<Result<OperationValue, String>>>,
    progress_rx: Option<Receiver<crate::disc_mastering::MasteringProgress>>,
    progress: Option<crate::disc_mastering::MasteringProgress>,
    movie: Option<std::sync::Arc<crate::photo_slideshow::Progress>>,
}
impl Default for OperationPanel {
    fn default() -> Self {
        Self {
            kind: "transport_srt",
            last_remote_key: None,
            remote_repeat_ms: crate::settings_registry::DVD_REMOTE_REPEAT_DELAY_MS as u64,
            action: "send",
            action_explicit: false,
            role: "caller",
            source: String::new(),
            output: String::new(),
            bind: String::new(),
            peer: String::new(),
            id: String::new(),
            workers: String::new(),
            bitrate: String::new(),
            height: String::new(),
            timeout: String::new(),
            fields: BTreeMap::new(),
            remap_defaults: OperationValue::Null,
            clip_defaults: OperationValue::Null,
            bool_defaults: BTreeMap::new(),
            configured_bools: BTreeSet::new(),
            steps: crate::planner::pipeline_steps(None).ok().and_then(|v| v.as_array().cloned()).unwrap_or_default(),
            selected_step: 0,
            steps_page: 0,
            list_page: 0,
            rows: BTreeMap::new(),
            list: None,
            queue_updates: None,
            job_page: 0,
            choices_page: 0,
            field_page: 0,
            dynamic_editing: String::new(),
            editing: "",
            result: String::new(),
            last_response: None,
            next_queue_poll: Instant::now(),
            running: false,
            refreshing: false,
            preview: None,
            picture_result: None,
            picture_frame: None,
            picture_open: false,
            menu_result: None,
            menu_frame: None,
            menu_open: false,
            preview_bundle_rx: None,
            preview_view: crate::preview_viewport::PreviewView::new(
                crate::preview_viewport::Rect::new(48, 152, 1104, 494),
            ),
            preview_before: None,
            preview_after: None,
            preview_rendered: None,
            preview_source: None,
            preview_request: None,
            preview_base_frames: (0, 0),
            preview_frame_counts: (0, 0),
            preview_meta: String::new(),
            color_frames: None,
            color_view: false,
            color_preview_rx: None,
            color_preview_key: String::new(),
            color_preview_pending: String::new(),
            color_preview_error: String::new(),
            previewing: false,
            receiver: None,
            progress_rx: None,
            progress: None,
            movie: None,
        }
    }
}
impl OperationPanel {
    fn visible_fields(&self) -> Vec<&'static str> {
        let mut fields = widget_list(self.kind, "fields");
        if self.kind == "photo_slideshow" {
            if self.field("controls") != "professional" {
                fields.truncate(6);
            } else if self.field("motion") != "manual" {
                fields.retain(|f| !matches!(f.split(':').next(), Some("zoom_start" | "zoom_end" | "pan_x" | "pan_y")));
            }
        } else if self.kind == "dvd_nav" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "menu_picture" => {
                        matches!(key, "source" | "output")
                            || MENU_FIELDS
                                .iter()
                                .any(|spec| spec.split(':').next() == Some(key))
                    }
                    "subpicture_png" => matches!(key, "packet" | "palette" | "output"),
                    "advance" => matches!(key, "source" | "millis"),
                    "open_menu" => matches!(key, "source" | "menu_title" | "menu_number" | "button"),
                    "play" => matches!(key, "source" | "output" | "title" | "chapter" | "angle" | "audio" | "subtitle"),
                    _ => matches!(key, "source" | "title" | "chapter" | "angle" | "audio" | "subtitle"),
                }
            });
        } else if self.kind == "legacy_intake" {
            fields.retain(|field| match field.split(':').next().unwrap_or("") {
                "sources" | "workers" => matches!(self.action, "probe" | "inspect"),
                "container" | "audio_resync_ms" => matches!(self.action, "convert" | "remux"),
                "output" => matches!(self.action, "demux" | "convert" | "remux"),
                "demux_extract_audio" => self.action == "demux",
                "video_codec" | "audio_codec" | "rate_control" | "bitrate_kbps"
                | "max_bitrate_kbps" | "vbr_passes" | "qp" | "crf" | "cfr" | "target_fps" => {
                    self.action == "convert"
                }
                _ => true,
            });
        } else if self.kind == "dvd_remote" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or_default();
                match self.action {
                    "press" => matches!(key, "source" | "button" | "repeat_delay_ms"
                        | "default_audio_language" | "default_subtitle_language" | "auto_skip_warnings"),
                    "jump" => matches!(key, "source" | "title" | "chapter" | "angle" | "audio" | "subtitle"),
                    "keymap" => key == "keymap" || (self.field("keymap") == "apply"
                        && matches!(key, "alias" | "button")),
                    "status" => matches!(key, "source" | "auto_skip_warnings"),
                    "frame" => matches!(key, "source" | "output"),
                    "window" => matches!(key, "source" | "window" | "hidden"),
                    _ => matches!(key, "source" | "auto_skip_warnings" | "resume_last_position"),
                }
            });
        } else if self.kind == "clip_color_match" {
            if let Ok(allowed) = crate::clip_color_match::allowed_fields_for_action(self.action) {
                fields.retain(|field| {
                    let key = field.split(':').next().unwrap_or_default();
                    allowed.contains(&key)
                });
            }
        } else if self.kind == "library_catalog" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "scan" => matches!(key, "root" | "directory"),
                    "save" => matches!(key, "source" | "destination" | "file_name" | "directory"),
                    _ => key == "directory",
                }
            });
        } else if self.kind == "recording_recovery_prompt" {
            // The list action scans everything; the decision actions name one
            // recording.
            fields.retain(|field| *field == "path:path" && self.action != "list");
        } else if self.kind == "radio_recorder" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "status" | "schedule_list" | "wishlist_list" | "history" => false,
                    "stations_list" => matches!(key, "query" | "genre" | "country"),
                    "station_add" => matches!(key, "id" | "name" | "url" | "genre" | "country"),
                    "station_remove" | "schedule_remove" => matches!(key, "id" | "station_id"),
                    "wishlist_remove" => key == "id",
                    "record_multi" => matches!(
                        key,
                        "station_ids"
                            | "output_dir"
                            | "output_format"
                            | "duration_seconds"
                            | "split_on_metadata"
                            | "write_tags"
                            | "max_parallel_stations"
                    ),
                    "record_station" => matches!(
                        key,
                        "station_id"
                            | "name"
                            | "url"
                            | "output_dir"
                            | "output_format"
                            | "duration_seconds"
                            | "split_on_metadata"
                            | "write_tags"
                    ),
                    "schedule_add" => matches!(
                        key,
                        "id"
                            | "name"
                            | "station_id"
                            | "url"
                            | "start_utc"
                            | "duration_seconds"
                            | "recurrence"
                            | "output_dir"
                            | "output_format"
                            | "split_on_metadata"
                            | "write_tags"
                            | "enabled"
                    ),
                    "schedule_run_due" => matches!(key, "now_utc" | "duration_seconds"),
                    "wishlist_add" => matches!(key, "id" | "query" | "artist" | "title"),
                    _ => true,
                }
            });
        } else if self.kind == "podcast_manager" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "status" | "list_subscriptions" => false,
                    "subscribe" => matches!(
                        key,
                        "feed_url"
                            | "output_dir"
                            | "output_format"
                            | "poll_interval_minutes"
                            | "auto_download"
                            | "max_episodes_retained"
                    ),
                    "unsubscribe" | "refresh" => key == "subscription_id",
                    "episodes" => matches!(key, "subscription_id" | "downloaded_only"),
                    "download_episode" => matches!(
                        key,
                        "subscription_id"
                            | "guid"
                            | "episode_index"
                            | "output_dir"
                            | "output_format"
                            | "write_tags"
                    ),
                    "schedule_set" => matches!(
                        key,
                        "subscription_id"
                            | "poll_interval_minutes"
                            | "auto_download"
                            | "auto_download_limit"
                            | "max_episodes_retained"
                            | "output_format"
                            | "schedule_enabled"
                    ),
                    "schedule_run_due" => matches!(key, "now_utc" | "write_tags"),
                    _ => true,
                }
            });
        } else if self.kind == "preview_viewport" {
            fields.retain(|field| crate::preview_viewport::accepts_field(
                self.action, field.split(':').next().unwrap_or_default()
            ));
        } else if self.kind == "per_app_audio" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "start" => match key {
                        "bit_depth" => self.field("format") != "aac",
                        "bitrate_kbps" => self.field("format") == "aac",
                        _ => true,
                    },
                    "stop" | "status" => key == "label",
                    _ => false,
                }
            });
        } else if self.kind == "output_projector" {
            // Every projector action carries its own field set, and the
            // engine refuses a request that names a field the action does
            // not accept. The panel shows and sends exactly one set.
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "open" => {
                        // A projector honours a different set of fields per
                        // mode, and the operation refuses a field the
                        // chosen mode cannot take. The panel shows the
                        // fields the mode honours, so the request it builds
                        // is one the projector can open.
                        let mode = self.effective_projector_mode();
                        match key {
                            "monitor" | "style" => mode == "fullscreen",
                            "x" | "y" | "width" | "height" | "resizable" => mode == "windowed",
                            "mode" | "source" | "always_on_top" | "hide_cursor"
                            | "save_on_exit" | "aspect_locked" | "safe_guides" | "badge" => true,
                            // A file is not a projector, and the open action
                            // refuses a source path it cannot honour.
                            _ => false,
                        }
                    }
                    "render_frame" => matches!(
                        key,
                        "projector"
                            | "source"
                            | "source_path"
                            | "output"
                            | "overwrite"
                            | "safe_guides"
                            | "badge"
                    ),
                    "close" => key == "projector",
                    "configure" => matches!(
                        key,
                        "default_mode"
                            | "always_on_top"
                            | "save_projectors_on_exit"
                            | "hide_cursor"
                            | "preserve_aspect_ratio"
                            | "default_monitor"
                            | "default_window_width"
                            | "default_window_height"
                    ),
                    _ => false,
                }
            });
        } else if self.kind == "cd_rip" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "status" | "drives" => false,
                    "inspect" | "cdtext" => matches!(
                        key,
                        "source" | "album" | "artist" | "genre" | "year"
                    ),
                    "rip" => matches!(
                        key,
                        "source"
                            | "output_dir"
                            | "tracks"
                            | "output_format"
                            | "name_template"
                            | "write_tags"
                            | "write_track_sheet"
                            | "include_pregap"
                            | "overwrite"
                            | "bitrate_kbps"
                            | "extraction_mode"
                            | "verify_reads"
                            | "max_rereads"
                            | "jitter_correction"
                            | "overlap_frames"
                            | "read_offset_samples"
                            | "abort_on_unrecoverable"
                            | "block_frames"
                            | "transfer_frames"
                            | "album"
                            | "artist"
                            | "genre"
                            | "year"
                    ),
                    _ => false,
                }
            });
        } else if self.kind == "audio_track_splitter" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "analyze" => matches!(
                        key,
                        "input"
                            | "silence_threshold_db"
                            | "min_silence_seconds"
                            | "detect_fades"
                            | "padding_ms"
                            | "manual_splits"
                    ),
                    "split" => matches!(
                        key,
                        "input"
                            | "output_dir"
                            | "output_format"
                            | "name_template"
                            | "write_tags"
                            | "track_sheet"
                            | "silence_threshold_db"
                            | "min_silence_seconds"
                            | "detect_fades"
                            | "padding_ms"
                            | "manual_splits"
                    ),
                    "tag" => matches!(
                        key,
                        "input"
                            | "output"
                            | "write_tags"
                            | "title"
                            | "artist"
                            | "album_artist"
                            | "album"
                            | "track_number"
                            | "track_total"
                            | "disc_number"
                            | "disc_total"
                            | "year"
                            | "genre"
                            | "comment"
                    ),
                    _ => false,
                }
            });
        } else if self.kind == "premiere_ingest" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                crate::premiere_ingest::IngestRequest::accepts(self.action, key)
            });
        } else if self.kind == "captions" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "report" => matches!(
                        key,
                        "source"
                            | "source_frame_rate"
                            | "target_frame_rate"
                            | "max_chars_per_line"
                            | "max_lines"
                    ),
                    "convert" => matches!(key, "source" | "output" | "format" | "overwrite"),
                    "conform" => matches!(
                        key,
                        "source"
                            | "output"
                            | "format"
                            | "source_frame_rate"
                            | "target_frame_rate"
                            | "overwrite"
                    ),
                    "shift" => {
                        matches!(key, "source" | "output" | "format" | "timing_offset_ms" | "overwrite")
                    }
                    "fix_overlaps" => {
                        matches!(key, "source" | "output" | "format" | "overlap_policy" | "overwrite")
                    }
                    "layout" => matches!(
                        key,
                        "source"
                            | "output"
                            | "format"
                            | "max_chars_per_line"
                            | "max_lines"
                            | "overwrite"
                    ),
                    "decode_cea" => {
                        matches!(key, "source" | "output" | "format" | "cea_channel" | "overwrite")
                    }
                    _ => matches!(key, "source"),
                }
            });
        } else if self.kind == "render_delay" {
            // Each action reads its own fields, and the engine refuses a
            // field the action does not accept. The panel asks the module
            // for the set, so it shows and sends exactly what the engine
            // reads.
            let allowed =
                disc_library::render_delay_filter::allowed_fields_for_action(&self.action);
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                allowed.contains(&key)
            });
        } else if self.kind == "streaming_outputs" {
            let allowed = crate::streaming_outputs::allowed_fields(self.action);
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                allowed.contains(&key)
            });
        } else if self.kind == "stream_health" {
            // Each stream health action reads its own fields, and the engine
            // refuses a field the action does not accept. The panel shows and
            // sends exactly the set the chosen action reads.
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "status" | "protocol" => matches!(key, "destination"),
                    "unwatch" => matches!(key, "destination"),
                    "watch" => matches!(
                        key,
                        "destination"
                            | "protocol"
                            | "url"
                            | "rungs"
                            | "rungs_per_step"
                            | "ring_capacity"
                            | "decision_capacity"
                    ),
                    "sample" => matches!(
                        key,
                        "destination"
                            | "rtt_ms"
                            | "jitter_ms"
                            | "packet_loss_percent"
                            | "bitrate_kbps"
                            | "dropped_frames"
                            | "send_buffer_percent"
                            | "frames_sent"
                            | "bytes_sent"
                            | "recorded_at_ms"
                    ),
                    "ladder" => matches!(
                        key,
                        "destination" | "rungs" | "rungs_per_step" | "decision_capacity"
                    ),
                    "thresholds" => matches!(
                        key,
                        "destination"
                            | "rtt_step_down_ms"
                            | "rtt_step_up_ms"
                            | "jitter_step_down_ms"
                            | "jitter_step_up_ms"
                            | "packet_loss_step_down_percent"
                            | "packet_loss_step_up_percent"
                            | "dropped_frames_step_down"
                            | "dropped_frames_step_up"
                            | "send_buffer_step_down_percent"
                            | "send_buffer_step_up_percent"
                            | "stable_samples_before_step_up"
                    ),
                    "evaluate" | "window" => matches!(key, "destination" | "window"),
                    "clear" | "reset" => matches!(key, "destination"),
                    _ => false,
                }
            });
        } else if self.kind == "jpeg2000" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "status" => matches!(
                        key,
                        "mode"
                            | "container"
                            | "decomposition_levels"
                            | "codeblock_width"
                            | "codeblock_height"
                            | "tile_width"
                            | "tile_height"
                            | "progression_order"
                            | "quality_layers"
                            | "quantization_step"
                            | "compression_ratio"
                            | "color_transform"
                            | "guard_bits"
                            | "workers"
                            | "yolo"
                            | "fps_num"
                            | "fps_den"
                            | "bit_depth"
                            | "signed_components"
                            | "output_format"
                    ),
                    "probe" => key == "source",
                    "encode_image" | "transcode" => matches!(
                        key,
                        "source"
                            | "output"
                            | "mode"
                            | "container"
                            | "decomposition_levels"
                            | "codeblock_width"
                            | "codeblock_height"
                            | "tile_width"
                            | "tile_height"
                            | "progression_order"
                            | "quality_layers"
                            | "quantization_step"
                            | "compression_ratio"
                            | "color_transform"
                            | "guard_bits"
                            | "workers"
                            | "yolo"
                            | "fps_num"
                            | "fps_den"
                            | "bit_depth"
                            | "signed_components"
                    ),
                    "decode_image" => matches!(key, "source" | "output" | "workers" | "yolo"),
                    "encode_video" => matches!(
                        key,
                        "source"
                            | "sources"
                            | "output"
                            | "mode"
                            | "container"
                            | "decomposition_levels"
                            | "codeblock_width"
                            | "codeblock_height"
                            | "tile_width"
                            | "tile_height"
                            | "progression_order"
                            | "quality_layers"
                            | "quantization_step"
                            | "compression_ratio"
                            | "color_transform"
                            | "guard_bits"
                            | "workers"
                            | "yolo"
                            | "fps_num"
                            | "fps_den"
                            | "bit_depth"
                            | "signed_components"
                    ),
                    "decode_video" => matches!(
                        key,
                        "source"
                            | "output_dir"
                            | "output"
                            | "frame_start"
                            | "frame_count"
                            | "output_format"
                            | "workers"
                            | "yolo"
                    ),
                    "verify" => matches!(key, "source" | "reference" | "workers" | "yolo"),
                    _ => false,
                }
            });
        } else if self.kind == "live_chapter_markers" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or("");
                match self.action {
                    "status" | "list_markers" | "split_now" | "pause" | "resume" => false,
                    "add_marker" => key == "label",
                    "rename_marker" => matches!(key, "id" | "label"),
                    "remove_marker" => key == "id",
                    "embed_chapters" => matches!(key, "source" | "output" | "journal" | "markers"),
                    "recover" => matches!(key, "directory" | "finalize"),
                    _ => false,
                }
            });
        } else if self.kind == "scene_collections" {
            fields.retain(|spec| {
                let key = spec.split(':').next().unwrap_or_default();
                match self.action {
                    "list" | "profiles_list" => key == "directory",
                    "create" => matches!(key, "directory" | "name"),
                    "show" | "delete" | "switch" => matches!(key, "directory" | "collection"),
                    "duplicate" | "rename" => {
                        matches!(key, "directory" | "collection" | "new_name")
                    }
                    "export" => matches!(
                        key,
                        "directory" | "collection" | "profile" | "path" | "format" | "overwrite"
                    ),
                    "import" => matches!(key, "directory" | "path" | "name" | "overwrite"),
                    "detect_missing" => {
                        matches!(key, "directory" | "collection" | "search_folder")
                    }
                    "relink" => matches!(
                        key,
                        "directory" | "collection" | "search_folder" | "dry_run" | "replacements"
                    ),
                    "profiles_create" | "profiles_delete" => {
                        matches!(key, "directory" | "profile")
                    }
                    "profiles_duplicate" | "profiles_rename" => {
                        matches!(key, "directory" | "profile" | "new_name")
                    }
                    "profiles_export" => {
                        matches!(key, "directory" | "profile" | "path" | "format" | "overwrite")
                    }
                    "profiles_import" => {
                        matches!(key, "directory" | "path" | "name" | "overwrite")
                    }
                    "profiles_apply" => {
                        matches!(key, "directory" | "collection" | "profile")
                    }
                    _ => key == "directory",
                }
            });
        } else if self.kind == "disc_mastering" {
            fields.retain(|spec| {
                let key = spec.split(':').next().unwrap_or_default();
                match self.action {
                    "list_burners" => false,
                    "master_iso" => matches!(
                        key,
                        "source" | "output" | "volume_label" | "filesystem"
                            | "verify_after_burn" | "finalize_disc" | "output_dir" | "sources"
                    ),
                    "append_session" => matches!(
                        key,
                        "image" | "source" | "volume_label" | "verify_after_burn"
                            | "finalize_disc" | "sources"
                    ),
                    "author_dvd" => matches!(
                        key,
                        "source" | "source_audio" | "output" | "iso_output" | "volume_label"
                            | "menu_title" | "aspect" | "audio_language" | "include_menu"
                            | "filesystem" | "verify_after_burn" | "finalize_disc"
                            | "output_dir" | "chapters"
                    ),
                    "author_bdmv" => matches!(
                        key,
                        "source" | "source_audio" | "output" | "iso_output" | "volume_label"
                            | "disc_title" | "audio_language" | "filesystem"
                            | "verify_after_burn" | "finalize_disc" | "output_dir" | "chapters"
                    ),
                    "author_cdda" => matches!(
                        key,
                        "source" | "output" | "album_title" | "album_performer"
                            | "write_cdtext_binary" | "verify_after_burn" | "output_dir" | "tracks"
                    ),
                    "author_mp3_cd" => matches!(
                        key,
                        "source" | "output" | "iso_output" | "volume_label"
                            | "album_title" | "album_performer" | "mp3_bitrate_kbps"
                            | "write_playlist" | "filesystem" | "verify_after_burn"
                            | "finalize_disc" | "output_dir" | "tracks"
                    ),
                    "verify" => matches!(key, "path" | "source"),
                    "burn_disc" => matches!(
                        key,
                        "image" | "device" | "write_speed" | "verify_after_burn" | "finalize_disc"
                    ),
                    "burn_audio_cd" => matches!(
                        key,
                        "image" | "source" | "device" | "write_speed"
                            | "verify_after_burn" | "finalize_disc"
                    ),
                    _ => true,
                }
            });
        } else if self.kind == "midi_control" {
            fields.retain(|spec| {
                let key = spec.split(':').next().unwrap_or_default();
                match self.action {
                    "devices" | "state" | "profiles" | "actions" | "learn_cancel" => false,
                    "profile_save" => key == "name",
                    "profile_delete" | "profile_activate" => key == "name",
                    "profile_export" => matches!(key, "name" | "path"),
                    "profile_import" => key == "path",
                    "bind" => matches!(key, "profile" | "trigger" | "target"),
                    "unbind" => matches!(key, "profile" | "trigger"),
                    "learn_start" => matches!(key, "profile" | "target" | "learn_timeout_ms"),
                    "feedback" => matches!(key, "enabled" | "lights" | "note_hold_ms"),
                    "run" => matches!(key, "bytes" | "path" | "note_hold_ms"),
                    "listen" => matches!(key, "duration_ms" | "learn_timeout_ms" | "note_hold_ms"),
                    _ => false,
                }
            });
        }
        if self.kind == "autopilot" {
            fields.retain(|field| {
                let key = field.split(':').next().unwrap_or_default();
                match self.action {
                    "propose" => !matches!(key, "proposal_id" | "subject" | "execute" | "output" | "audio_sync_reference"),
                    "plan" => !matches!(key, "proposal_id" | "subject")
                        && (!matches!(key, "output" | "audio_sync_reference") || self.effective_bool("execute")),
                    "accept" => !matches!(key, "source" | "peer_access")
                        && (!matches!(key, "output" | "audio_sync_reference") || self.effective_bool("execute")),
                    "execute" => !matches!(key, "proposal_id" | "peer_access" | "execute"),
                    _ => false,
                }
            });
        }
        if self.kind == "color_scopes" {
            if let Ok(allowed) = crate::color_scopes::allowed_fields_for_action(self.action) {
                fields.retain(|spec| {
                    let key = spec.split(':').next().unwrap_or("");
                    allowed.contains(&key)
                });
            }
        }
        if self.kind == "timecode_slate" {
            if let Ok(allowed) = crate::timecode_slate::allowed_fields_for_action(self.action) {
                fields.retain(|spec| {
                    let key = spec.split(':').next().unwrap_or("");
                    allowed.contains(&key)
                });
            }
        }
        fields
    }
    fn effective_projector_mode(&self) -> &'static str {
        match self.field("mode") {
            "windowed" => "windowed",
            _ => "fullscreen",
        }
    }
    fn effective_bool(&self, key: &str) -> bool {
        self.fields.get(key).map(|value| value == "true")
            .or_else(|| self.bool_defaults.get(key).copied()).unwrap_or(false)
    }
    fn field(&self, key: &str) -> &str {
        match key {
            "source" => &self.source,
            "output" => &self.output,
            "bind" => &self.bind,
            "peer" => &self.peer,
            "id" => &self.id,
            "workers" => &self.workers,
            "bitrate_kbps" => &self.bitrate,
            "height" => &self.height,
            "timeout_ms" => &self.timeout,
            _ => self.fields.get(key).map(String::as_str).unwrap_or(""),
        }
    }
    fn field_mut(&mut self, key: &str) -> Option<&mut String> {
        match key {
            "source" => Some(&mut self.source),
            "output" => Some(&mut self.output),
            "bind" => Some(&mut self.bind),
            "peer" => Some(&mut self.peer),
            "id" => Some(&mut self.id),
            "workers" => Some(&mut self.workers),
            "bitrate_kbps" => Some(&mut self.bitrate),
            "height" => Some(&mut self.height),
            "timeout_ms" => Some(&mut self.timeout),
            _ => Some(self.fields.entry(key.to_owned()).or_default()),
        }
    }
    fn input(&mut self, s: &str) {
        let editing = if self.dynamic_editing.is_empty() {
            self.editing.to_owned()
        } else {
            self.dynamic_editing.clone()
        };
        if self.kind == "per_app_audio" && editing == "output" {
            // Overwrite consent is specific to the path on screen.
            self.fields.remove("overwrite");
        }
        if let Some(field) = self.field_mut(&editing) {
            for ch in s.chars() {
                if ch == '\u{8}' {
                    field.pop();
                } else if !ch.is_control() {
                    field.push(ch);
                }
            }
        }
    }
    fn payload(&self) -> Result<String, String> {
        let mut values = serde_json::Map::new();
        let restore_presets_tape_mode = self.kind == "restore_presets"
            && !self.action_explicit
            && ["preset", "width", "height", "target", "ask"]
                .iter()
                .any(|k| !self.field(k).is_empty());
        if matches!(
            self.kind,
            "transport_srt"
                | "transport_rist"
                | "render_queue"
                | "dvd_nav"
                | "dvd_remote"
                | "network_delivery"
                | "memory_budget"
                | "autopilot"
                | "library_catalog"
                | "preview_viewport"
                | "per_app_audio"
                | "output_projector"
                | "audio_track_splitter"
                | "cd_rip"
                | "recording_recovery_prompt"
                | "radio_recorder"
                | "podcast_manager"
                | "radio_hub"
                | "podcast_hub"
                | "audiobook_hub"
                | "recording_pause"
                | "color_scopes"
                | "spherical_video"
                | "clip_color_match"
                | "captions"
                | "timecode_slate"
                | "render_delay"
                | "streaming_outputs"
                | "stream_health"
                | "jpeg2000"
                | "live_chapter_markers"
                | "scene_collections"
                | "disc_mastering"
                | "whep_studio"
                | "radio_podcast"
                | "midi_control"
                | "premiere_ingest"
                | "broadcast_capture"
        ) || self.kind == "legacy_intake"
            || (self.kind == "restore_presets" && !restore_presets_tape_mode)
        {
            values.insert("action".into(), self.action.into());
        }
        if self.kind == "transport_srt" || self.kind == "transport_rist" {
            values.insert("role".into(), self.role.into());
        }
        for spec in self.visible_fields() {
            let mut parts = spec.split(':');
            let key = parts.next().unwrap_or("");
            let kind = parts.next().unwrap_or("text");
            if self.kind == "photo_slideshow" && key == "controls" {
                continue;
            }
            if self.kind == "render_queue" {
                match self.action {
                    "watch_status" | "watch_stop" | "list" if key != "action" => continue,
                    "watch_start" if !matches!(key, "directory" | "presets" | "preset" | "priority" | "settle_ms" | "ignore_suffixes" | "bitrate_kbps" | "height" | "workers" | "poll_ms" | "retries") => continue,
                    _ => {}
                }
            }
            if self.kind == "whep_studio" {
                match self.action {
                    "start" if !matches!(key, "name" | "http_port" | "bind" | "token" | "yolo") => continue,
                    "connect" if !matches!(key, "name" | "url" | "token" | "yolo") => continue,
                    "stop" | "status" | "sessions" | "disconnect" if key != "name" => continue,
                    _ => {}
                }
            }
            let raw = match (self.kind, key, self.field(key)) {
                ("per_app_audio", "bitrate_kbps", "") => self.field("default_bitrate"),
                (_, _, raw) => raw,
            };
            if raw.is_empty() {
                continue;
            }
            let value = match kind {
                "text" if self.kind == "radio_recorder" && key == "station_ids" => {
                    let ids: Vec<_> = raw.split([',', ';'])
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(|s| OperationValue::String(s.to_owned()))
                        .collect();
                    if ids.is_empty() {
                        return Err("Enter station IDs separated by commas.".into());
                    }
                    OperationValue::Array(ids)
                }
                "choice" if matches!(self.kind, "color_scopes" | "clip_color_match") && key == "output_depth" => OperationValue::from(
                    raw.parse::<u64>().map_err(|_| "output_depth must be 8 or 16")?,
                ),
                "int" => OperationValue::from(
                    raw.parse::<i64>()
                        .map_err(|_| format!("{key} must be an integer"))?,
                ),
                "uint" => OperationValue::from(
                    raw.parse::<u64>()
                        .map_err(|_| format!("{key} must be a non-negative integer"))?,
                ),
                "float" => {
                    let number = raw
                        .parse::<f64>()
                        .map_err(|_| format!("{key} must be a number"))?;
                    if !number.is_finite() {
                        return Err(format!("{key} must be finite"));
                    }
                    OperationValue::from(number)
                }
                "bool" => match raw {
                    "true" => OperationValue::Bool(true),
                    "false" => OperationValue::Bool(false),
                    _ => return Err(format!("{key} must be true or false")),
                },
                "choice" => {
                    let options = parts.next().unwrap_or("");
                    if !options.is_empty() && !options.split('|').any(|option| option == raw) {
                        return Err(format!(
                            "{key} must be one of {}",
                            options.split('|').collect::<Vec<_>>().join(", ")
                        ));
                    }
                    if self.kind == "per_app_audio" && key == "bit_depth" {
                        OperationValue::from(raw.parse::<u32>().map_err(|_| "Invalid bit depth")?)
                    } else {
                        OperationValue::String(raw.to_owned())
                    }
                }
                "list" => continue,
                _ => {
                    if self.kind == "vhs_restore" && key == "head_switch" {
                        crate::vhs_restore::HeadSwitch::parse(raw)?;
                        if let Ok(n) = raw.trim().parse::<u64>() {
                            OperationValue::from(n)
                        } else {
                            OperationValue::String(raw.trim().to_owned())
                        }
                    } else if self.kind == "premiere_ingest" && key == "frame_rate" {
                        crate::premiere_ingest::cfr::resolve_rate(raw)?;
                        OperationValue::String(raw.trim().to_owned())
                    } else if self.kind == "vhs_restore" && key == "hum" {
                        let lower = raw.trim().to_ascii_lowercase();
                        if matches!(lower.as_str(), "auto" | "off" | "none") {
                            OperationValue::String(lower)
                        } else {
                            let freq: f64 = raw.trim().parse().map_err(|_| {
                                format!("hum needs auto, off or a frequency, got {raw}")
                            })?;
                            if !freq.is_finite()
                                || !(0.0..=crate::vhs_restore::MAX_HUM_FREQUENCY).contains(&freq)
                            {
                                return Err(format!(
                                    "hum needs auto, off or a frequency in 0..={}, got {raw}",
                                    crate::vhs_restore::MAX_HUM_FREQUENCY
                                ));
                            }
                            OperationValue::from(freq)
                        }
                    } else {
                        OperationValue::String(raw.to_owned())
                    }
                }
            };
            if self.kind == "network_delivery" {
                let keep = match self.action {
                    "verify" => key == "output",
                    "recover" => matches!(
                        key,
                        "output"
                            | "chunk_bytes"
                            | "max_attempts"
                            | "retry_backoff_ms"
                            | "reserve_bytes"
                    ),
                    _ => true,
                };
                if !keep {
                    continue;
                }
            }
            if self.kind == "memory_budget" {
                let keep = match self.action {
                    "status" => false,
                    "configure" => matches!(key, "mode" | "ceiling_bytes" | "reserve_bytes"),
                    "policy" => key == "mode",
                    "reserve" => key == "reserve_bytes",
                    "ceiling" => key == "ceiling_bytes",
                    "load" => matches!(key, "name" | "system_bytes" | "accelerator_bytes"),
                    "unload" | "touch" => key == "name",
                    _ => false,
                };
                if !keep {
                    continue;
                }
            }
            if self.kind == "library_catalog" {
                let keep = match self.action {
                    "scan" => matches!(key, "root" | "directory"),
                    "save" => matches!(key, "source" | "destination" | "file_name" | "directory"),
                    "report" | "recover" | "status" => key == "directory",
                    _ => false,
                };
                if !keep {
                    continue;
                }
            }
            if self.kind == "cd_rip" {
                let keep = match self.action {
                    "status" | "drives" => false,
                    "inspect" | "cdtext" => matches!(
                        key,
                        "source" | "album" | "artist" | "genre" | "year"
                    ),
                    "rip" => matches!(
                        key,
                        "source"
                            | "output_dir"
                            | "tracks"
                            | "output_format"
                            | "name_template"
                            | "write_tags"
                            | "write_track_sheet"
                            | "include_pregap"
                            | "overwrite"
                            | "bitrate_kbps"
                            | "extraction_mode"
                            | "verify_reads"
                            | "max_rereads"
                            | "jitter_correction"
                            | "overlap_frames"
                            | "read_offset_samples"
                            | "abort_on_unrecoverable"
                            | "block_frames"
                            | "transfer_frames"
                            | "album"
                            | "artist"
                            | "genre"
                            | "year"
                    ),
                    _ => false,
                };
                if !keep {
                    continue;
                }
            }
            if self.kind == "per_app_audio" && key == "match_priority"
                && self.field("window").trim().is_empty()
            {
                continue;
            }
            if self.kind == "per_app_audio" && key == "channel_layout"
                && raw == "source"
                && (!self.field("channels").trim().is_empty()
                    || !self.field("channel_map").trim().is_empty())
            {
                continue;
            }
            let value = if self.kind == "per_app_audio" && key == "channel_map" {
                let items: Vec<OperationValue> = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| OperationValue::String(s.to_ascii_uppercase()))
                    .collect();
                if items.is_empty() {
                    continue;
                }
                OperationValue::Array(items)
            } else {
                value
            };
            if self.kind == "audio_track_splitter" {
                let keep = match self.action {
                    "analyze" => matches!(
                        key,
                        "input"
                            | "silence_threshold_db"
                            | "min_silence_seconds"
                            | "detect_fades"
                            | "padding_ms"
                            | "manual_splits"
                    ),
                    "split" => matches!(
                        key,
                        "input"
                            | "output_dir"
                            | "output_format"
                            | "silence_threshold_db"
                            | "min_silence_seconds"
                            | "detect_fades"
                            | "padding_ms"
                            | "manual_splits"
                            | "name_template"
                            | "write_tags"
                            | "track_sheet"
                    ),
                    "tag" => matches!(
                        key,
                        "input"
                            | "output"
                            | "write_tags"
                            | "title"
                            | "artist"
                            | "album_artist"
                            | "album"
                            | "track_number"
                            | "track_total"
                            | "disc_number"
                            | "disc_total"
                            | "year"
                            | "genre"
                            | "comment"
                    ),
                    _ => false,
                };
                if !keep {
                    continue;
                }
            }
            if self.kind == "streaming_outputs" {
                if !crate::streaming_outputs::allowed_fields(self.action).contains(&key) {
                    continue;
                }
            }
            if self.kind == "restore_presets" {
                let keep = if restore_presets_tape_mode {
                    matches!(key, "preset" | "width" | "height" | "target" | "ask")
                } else {
                    match self.action {
                        "list" | "status" => false,
                        "show" | "delete" => matches!(key, "id" | "preset"),
                        "plan" => matches!(
                            key,
                            "id"
                                | "preset"
                                | "source"
                                | "target_height"
                                | "width"
                                | "height"
                                | "target"
                                | "ask"
                                | "field_order"
                        ),
                        "apply" => matches!(
                            key,
                            "id"
                                | "preset"
                                | "source"
                                | "output"
                                | "target_height"
                                | "target"
                                | "container"
                                | "ask"
                                | "field_order"
                        ),
                        "preview" => matches!(
                            key,
                            "id"
                                | "preset"
                                | "source"
                                | "output"
                                | "target_height"
                                | "target"
                                | "ask"
                                | "field_order"
                                | "frame_index"
                        ),
                        "save" => matches!(
                            key,
                            "id" | "label" | "description" | "class" | "based_on" | "overwrite"
                        ),
                        "duplicate" => {
                            matches!(key, "id" | "preset" | "new_id" | "label" | "overwrite")
                        }
                        "export" => matches!(key, "id" | "preset" | "output"),
                        "import" => matches!(key, "source" | "overwrite"),
                        _ => true,
                    }
                };
                if !keep {
                    continue;
                }
            }
            if self.kind == "live_chapter_markers" {
                let keep = match self.action {
                    "status" | "list_markers" | "split_now" | "pause" | "resume" => false,
                    "add_marker" => key == "label",
                    "rename_marker" => matches!(key, "id" | "label"),
                    "remove_marker" => key == "id",
                    "embed_chapters" => matches!(key, "source" | "output" | "journal"),
                    "recover" => matches!(key, "directory" | "finalize"),
                    _ => false,
                };
                if !keep {
                    continue;
                }
            }
            values.insert(key.to_owned(), value);
        }
        if self.kind == "per_app_audio" && self.action == "start" {
            let targets = ["pid", "window", "executable"]
                .iter()
                .filter(|key| !self.field(key).trim().is_empty())
                .count();
            if targets != 1 {
                return Err("Choose one audio target using a PID, window or executable.".into());
            }
            if let Some(pid) = values.get("pid").and_then(OperationValue::as_u64) {
                if !(1..=u64::from(u32::MAX)).contains(&pid) {
                    return Err("PID must be between 1 and 4294967295.".into());
                }
            }
            if self.output.trim().is_empty() {
                return Err("Enter an output file for this recording.".into());
            }
            if let Some(rate) = values.get("bitrate_kbps").and_then(OperationValue::as_u64) {
                if !(16..=4608).contains(&rate) {
                    return Err("AAC bitrate must be between 16 and 4608 kbps.".into());
                }
            }
            if let Some(sr) = values.get("sample_rate").and_then(OperationValue::as_u64) {
                if !(1..=u64::from(u32::MAX)).contains(&sr) {
                    return Err("Sample rate must be between 1 and 4294967295 Hz.".into());
                }
            }
            if let Some(ch) = values.get("channels").and_then(OperationValue::as_u64) {
                if !(1..=64).contains(&ch) {
                    return Err("Channels must be between 1 and 64.".into());
                }
            }
            if values.get("duration_ms").and_then(OperationValue::as_u64) == Some(0) {
                return Err("Enter a positive duration or leave it blank to stop manually.".into());
            }
            crate::per_app_audio::validate_request(&OperationValue::Object(values.clone()))?;
        }
        for (key, rows) in &self.rows {
            if self.kind == "render_queue" && matches!(self.action, "watch_status" | "watch_stop" | "list") { continue; }
            if self.kind == "color_scopes"
                && !crate::color_scopes::allowed_fields_for_action(self.action)
                    .is_ok_and(|allowed| allowed.contains(&key.as_str()))
            {
                continue;
            }
            if self.kind == "clip_color_match"
                && !crate::clip_color_match::allowed_fields_for_action(self.action)
                    .is_ok_and(|allowed| allowed.contains(&key.as_str()))
            {
                continue;
            }
            if self.kind == "audio_track_splitter" && !matches!(self.action, "analyze" | "split") { continue; }
            if self.kind == "streaming_outputs" {
                let keep_rows = match self.action {
                    "fanout" => key == "targets",
                    "vcam" => key == "supported_formats",
                    _ => false,
                };
                if !keep_rows {
                    continue;
                }
            }
            if self.kind == "live_chapter_markers" && (self.action != "embed_chapters" || key != "markers") {
                continue;
            }
            if self.kind == "scene_collections" && (self.action != "relink" || key != "replacements") {
                continue;
            }
            if !rows.is_empty() {
                if self.kind == "timeline_edl" && key == "sources" {
                    let mut map = serde_json::Map::new();
                    for row in rows {
                        map.insert(row["reel"].as_str().ok_or("Enter reel")?.into(),
                            row["path"].as_str().ok_or("Enter reel path")?.into());
                    }
                    values.insert(key.clone(), OperationValue::Object(map));
                } else if self.kind == "live_chapter_markers" && key == "markers" {
                    let markers: Vec<OperationValue> = rows
                        .iter()
                        .enumerate()
                        .map(|(index, row)| {
                            let mut obj = row.as_object().cloned().unwrap_or_default();
                            obj.entry("id".to_owned())
                                .or_insert_with(|| OperationValue::from((index + 1) as u64));
                            OperationValue::Object(obj)
                        })
                        .collect();
                    values.insert(key.clone(), OperationValue::Array(markers));
                } else if self.kind == "scene_collections" && key == "replacements" {
                    let mut map = serde_json::Map::new();
                    for row in rows {
                        map.insert(
                            row["from"].as_str().ok_or("Enter missing path")?.into(),
                            row["to"].as_str().ok_or("Enter replacement path")?.into(),
                        );
                    }
                    values.insert(key.clone(), OperationValue::Object(map));
                } else { values.insert(key.clone(), OperationValue::Array(rows.clone())); }
            }
        }
        if self.kind == "cd_rip" {
            // The track list is edited as a table of rows, so the payload
            // carries the track numbers themselves rather than the rows.
            if let Some(OperationValue::Array(rows)) = values.remove("tracks") {
                let mut numbers: Vec<OperationValue> = Vec::with_capacity(rows.len());
                for row in rows {
                    let number = match &row {
                        OperationValue::Object(object) => object
                            .get("number")
                            .cloned()
                            .ok_or("Enter the track number")?,
                        other => other.clone(),
                    };
                    numbers.push(number);
                }
                values.insert("tracks".into(), OperationValue::Array(numbers));
            }
        }
        if self.kind == "interchange_atoms" {
            if let Some(rate) = values.remove("timecode_rate") {
                let mut timecode = serde_json::Map::new();
                timecode.insert("rate".into(), rate);
                for name in ["hours", "minutes", "seconds", "frames", "drop_frame"] {
                    if let Some(value) = values.remove(&format!("timecode_{name}")) { timecode.insert(name.into(), value); }
                }
                values.insert("timecode".into(), OperationValue::Object(timecode));
            }
        }
        if self.kind == "hotkey_macros" {
            if let Some(OperationValue::Array(rows)) = values.remove("macros") {
                let mut grouped: BTreeMap<String, Vec<OperationValue>> = BTreeMap::new();
                for row in rows {
                    let name = row["name"].as_str().ok_or("Enter macro name")?.to_owned();
                    let kind = row["operation_kind"].as_str().ok_or("Enter macro operation")?;
                    let operation = match kind {
                        "record" => serde_json::json!({"kind":"toggle_recording"}),
                        "replay" => serde_json::json!({"kind":"flush_replay_buffer"}),
                        "mute" => serde_json::json!({"kind":"toggle_source_mute"}),
                        "stream" => serde_json::json!({"kind":"toggle_streaming"}),
                        "scene" => serde_json::json!({"kind":"switch_scene","scene":row["scene"]}),
                        "macro" => serde_json::json!({"kind":"run_macro","name":row["macro_name"]}),
                        "chapter_marker" | "add_chapter_marker" => serde_json::json!({"kind":"add_chapter_marker","label":row["scene"].as_str().unwrap_or("")}),
                        "split" | "split_recording" => serde_json::json!({"kind":"split_recording"}),
                        _ => return Err("Unknown macro operation".into()),
                    };
                    grouped.entry(name).or_default().push(serde_json::json!({"delay_ms":row["delay_ms"].as_u64().unwrap_or(0),"operation":operation}));
                }
                values.insert("macros".into(), OperationValue::Array(grouped.into_iter().map(|(name,steps)| serde_json::json!({"name":name,"steps":steps})).collect()));
            }
        }
        if !self.steps.is_empty()
            && (self.kind == "capture_stop"
                || (self.kind == "render_queue" && matches!(self.action, "render" | "submit" | "watch_start")))
        {
            values.insert("steps".into(), OperationValue::Array(self.steps.clone()));
        }
        for (path_field, target, json_file) in [
            ("text_file", "text", false),
            ("template_file", "template", true),
            ("bindings_file", "bindings", true),
        ] {
            if let Some(path) = values
                .remove(path_field)
                .and_then(|v| v.as_str().map(str::to_owned))
            {
                let content = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?;
                let value = if json_file {
                    serde_json::from_str(&content).map_err(|e| format!("{path}: {e}"))?
                } else {
                    OperationValue::String(content)
                };
                values.insert(target.to_owned(), value);
            }
        }
        if self.kind == "source_switch" {
            if let Some(id) = values.remove("source_id") {
                values.insert("id".into(), id);
            }
        }
        if self.kind == "hotkey_macros" {
            if let Some(choice) = values.remove("shortcut") {
                let stroke = self.field("stroke");
                if stroke.is_empty() {
                    return Err("Enter a shortcut stroke".into());
                }
                let action = match choice.as_str() {
                    Some("record") => serde_json::json!({"kind":"toggle_recording"}),
                    Some("replay") => serde_json::json!({"kind":"flush_replay_buffer"}),
                    Some("scene") => {
                        serde_json::json!({"kind":"switch_scene","scene":self.field("scene")})
                    }
                    Some("mute") => serde_json::json!({"kind":"toggle_source_mute"}),
                    Some("stream") => serde_json::json!({"kind":"toggle_streaming"}),
                    Some("macro") => serde_json::json!({"kind":"run_macro","name":self.field("name")}),
                    Some("chapter_marker") => serde_json::json!({"kind":"add_chapter_marker","label":self.field("name")}),
                    Some("split") => serde_json::json!({"kind":"split_recording"}),
                    _ => return Err("Unknown shortcut".into()),
                };
                values.insert("bindings".into(), serde_json::json!({(stroke): action}));
                if values.get("profile").is_some() { values.remove("bindings"); }
            }
        }
        if self.kind == "render_queue" && self.action == "watch_start" {
            let preset = self.field("preset");
            let preset = if preset.is_empty() { "video" } else { preset };
            let suffix = if preset == "audio" {
                ".master.wav"
            } else {
                ".master.mp4"
            };
            values.remove("preset");
            values
                .entry("presets")
                .or_insert_with(|| serde_json::json!([{"name":preset,"output_suffix":suffix}]));
            if let Some(raw) = values
                .remove("ignore_suffixes")
                .and_then(|v| v.as_str().map(str::to_owned))
            {
                values.insert(
                    "ignore_suffixes".into(),
                    OperationValue::Array(
                        raw.split(';')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| OperationValue::String(s.to_owned()))
                            .collect(),
                    ),
                );
            }
        }
        if self.kind == "audio_track_splitter" && self.action == "tag" {
            // The tag action carries one nested tag object: gather the flat
            // tag fields into it and drop the ones left empty.
            let mut tags = serde_json::Map::new();
            for name in ["title", "artist", "album_artist", "album", "genre", "comment"] {
                if let Some(OperationValue::String(v)) = values.remove(name) {
                    if !v.is_empty() {
                        tags.insert(name.into(), OperationValue::String(v));
                    }
                }
            }
            for name in ["track_number", "track_total", "disc_number", "disc_total", "year"] {
                if let Some(value) = values.remove(name) {
                    tags.insert(name.into(), value);
                }
            }
            if !tags.is_empty() {
                values.insert("tags".into(), OperationValue::Object(tags));
            }
        }
        if self.kind == "legacy_intake" {
            if let Some(raw) = values
                .remove("sources")
                .and_then(|v| v.as_str().map(str::to_owned))
            {
                values.insert(
                    "sources".into(),
                    OperationValue::Array(
                        raw.split([';', '\n'])
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(|s| OperationValue::String(s.to_owned()))
                            .collect(),
                    ),
                );
            }
        }
        serde_json::to_string(&OperationValue::Object(values)).map_err(|e| e.to_string())
    }
}
impl App {
    fn offer_recording_recovery(&mut self) -> R<()> {
        if !crate::recording_recovery_prompt::prompt_enabled() {
            return Ok(());
        }
        let response = crate::recording_recovery_prompt::list()?;
        let count = response["recordings"].as_array().map_or(0, Vec::len);
        if count > 0 {
            self.operation_action("op:kind:recording_recovery_prompt")?;
            self.page = Page::Operations;
            self.set_recovery_selection(&response);
            self.operation.result = format_recording_recovery_prompt_lines(&response).join("\n");
            self.operation.last_response = Some(response);
            self.status = if count == 1 {
                "One unfinished recording needs a decision.".into()
            } else {
                format!("{count} unfinished recordings need a decision.")
            };
        } else if let Some(warning) = response["warnings"][0].as_str() {
            self.status = format!("Recording recovery: {warning}");
        }
        Ok(())
    }

    fn set_recovery_selection(&mut self, response: &OperationValue) {
        self.operation.fields.remove("path");
        let next = match response["action"].as_str() {
            Some("list") => response["recordings"][0]["path"].as_str(),
            Some("discard") => response["review_path"].as_str(),
            Some("restore") => response["restored_to"].as_str(),
            _ => None,
        };
        if let Some(path) = next {
            self.operation.fields.insert("path".into(), path.to_owned());
        }
    }

    fn remote_key(&mut self, key: usize, repeated: bool) -> bool {
        if self.page != Page::Operations || self.operation.kind != "dvd_remote"
            || self.operation.action != "press" || !self.operation.editing.is_empty()
            || !self.operation.dynamic_editing.is_empty() || self.operation.list.is_some()
        {
            return false;
        }
        let Some(button) = crate::dvd_remote_window::navigation_button(key) else {
            return false;
        };
        let delay = self.operation.field("repeat_delay_ms").parse::<u64>()
            .unwrap_or(self.operation.remote_repeat_ms);
        if self.operation.running || (repeated && self.operation.last_remote_key.is_some_and(
            |(last, at)| last == key && at.elapsed() < Duration::from_millis(delay)
        )) {
            return true;
        }
        self.operation.last_remote_key = Some((key, Instant::now()));
        if let Err(e) = self.operation_action(&format!("op:remote:{button}")) {
            self.status = e;
        }
        true
    }
    fn operation_action(&mut self, key: &str) -> R<()> {
        let res = self.operation_action_inner(key);
        if let Err(ref e) = res {
            self.operation.preview = None;
            self.operation.last_response = None;
            self.operation.picture_frame = None;
            self.operation.menu_frame = None;
            self.operation.menu_open = false;
            self.operation.job_page = 0;
            self.operation.result = format!("Error: {e}");
        }
        res
    }
    fn operation_action_inner(&mut self, key: &str) -> R<()> {
        if key == "operations_page" {
            self.page = Page::Operations;
            return Ok(());
        }
        if key == "op:menu-close" || key == "op:menu-view" {
            self.operation.picture_open = key == "op:menu-view" && self.operation.picture_frame.is_some();
            self.operation.menu_open = key == "op:menu-view" && self.operation.menu_frame.is_some();
            return Ok(());
        }
        if key == "op:remote-window" {
            if self.remote_window.is_some() {
                self.remote_window = None;
                self.operation.result = "Native remote window closed.".into();
                return Ok(());
            }
            let src = self.operation.field("source").trim().to_owned();
            if src.is_empty() {
                return Err("Provide a source disc path".into());
            }
            let hidden = self.win == 0;
            let session = crate::dvd_remote_window::RemoteSession::open(
                std::path::Path::new(&src),
                &crate::queue::home(),
                "Disc Remote",
                hidden,
            )?;
            self.operation.last_response = Some(session.last_report.clone());
            self.operation.result = format_remote_lines(&session.last_report).join("\n");
            if let Some(ref f) = session.last_frame {
                self.operation.menu_frame = Some(MenuFrame {
                    width: f.width,
                    height: f.height,
                    rgba: f.rgba.clone(),
                    _preview_lease: None,
                });
            }
            self.remote_window = Some(session);
            return Ok(());
        }
        if key == "op:color-close" || key == "op:color-view" {
            self.operation.color_view = key == "op:color-view" && self.operation.color_frames.is_some();
            return Ok(());
        }
        if key == "op:action:watch_stop" && self.operation.refreshing {
            self.operation.receiver = None;
            self.operation.queue_updates = None;
            self.operation.running = false;
            self.operation.refreshing = false;
            self.operation.last_response = None;
        }
        if key == "op:cancel-movie" {
            if let Some(movie) = &self.operation.movie { movie.cancel(); }
            return Ok(());
        }
        if self.operation.running && !key.starts_with("op:jobs:") {
            self.operation.result = "An operation is running".into();
            return Ok(());
        }
        if let Some(selection) = key.strip_prefix("op:audio-session:") {
            if self.operation.kind != "per_app_audio" || self.operation.action != "list_sessions" {
                return Err("List audio sessions before choosing an application.".into());
            }
            let (index, target) = selection.split_once(':').unwrap_or((selection, "pid"));
            let index = index.parse::<usize>().map_err(|_| "Invalid session")?;
            let session = self.operation.last_response.as_ref()
                .and_then(|response| response["sessions"].get(index))
                .ok_or("Refresh the sessions list to select a current application.")?;
            let (field, value) = match target {
                "pid" => ("pid", audio_session_pid(session).ok_or("No PID available")?.to_string()),
                "executable" => ("executable", session["executable"].as_str()
                    .filter(|s| !s.is_empty()).ok_or("No executable available")?.to_owned()),
                _ => {
                    let n = target.strip_prefix("window:").and_then(|s| s.parse::<usize>().ok())
                        .ok_or("Invalid window selection")?;
                    let window = session["windows"][n]["window"].as_str()
                        .filter(|s| !s.is_empty()).ok_or("No window available")?;
                    ("window", window.to_owned())
                }
            };
            self.operation_action_inner("op:action:start")?;
            for key in ["pid", "window", "executable"] {
                self.operation.fields.remove(key);
            }
            self.operation.fields.insert(field.into(), value);
            return Ok(());
        }
        if let Some(button) = key.strip_prefix("op:remote:") {
            if self.operation.kind != "dvd_remote" || self.operation.action != "press"
                || !crate::dvd_remote::BUTTONS.contains(&button)
            {
                return Err("Unknown remote button".into());
            }
            self.operation.editing = "";
            self.operation.dynamic_editing.clear();
            self.operation.fields.insert("button".into(), button.into());
            self.operation.job_page = 0;
            return self.operation_action_inner("op:execute");
        }
        if key == "op:step" {
            let mut step: OperationValue =
                serde_json::from_str(&self.operation.payload()?).map_err(|e| e.to_string())?;
            let args = step.as_object_mut().ok_or("Expected media fields")?;
            args.remove("source");
            args.remove("output");
            args.insert("operation".into(), self.operation.kind.into());
            let mut steps = self.operation.steps.clone();
            steps.push(step);
            crate::planner::media_steps(&OperationValue::Array(steps.clone()))?;
            self.operation.steps = steps;
            self.operation.selected_step = self.operation.steps.len() - 1;
            self.operation.last_response = None;
            self.operation.result =
                "Step added. Choose Render queue or Recording stop to apply it.".into();
            return Ok(());
        }
        if key == "op:undo" {
            self.operation.steps.pop();
            self.operation.selected_step = self.operation.selected_step.min(self.operation.steps.len().saturating_sub(1));
            return Ok(());
        }
        if let Some(index) = key.strip_prefix("op:step-select:") {
            let index = index.parse::<usize>().map_err(|_| "Invalid step")?;
            if index >= self.operation.steps.len() { return Err("Unknown step".into()); }
            self.operation.selected_step = index;
            return Ok(());
        }
        if matches!(key, "op:step-up" | "op:step-down" | "op:step-remove") {
            let index = self.operation.selected_step;
            if index >= self.operation.steps.len() { return Err("Choose a step".into()); }
            let mut steps = self.operation.steps.clone();
            match key {
                "op:step-up" if index > 0 => { steps.swap(index, index - 1); self.operation.selected_step -= 1; }
                "op:step-down" if index + 1 < steps.len() => { steps.swap(index, index + 1); self.operation.selected_step += 1; }
                "op:step-remove" => { steps.remove(index); self.operation.selected_step = index.min(steps.len().saturating_sub(1)); }
                _ => return Ok(()),
            }
            crate::planner::media_steps(&OperationValue::Array(steps.clone()))?;
            self.operation.steps = steps;
            return Ok(());
        }
        if key == "op:step-save" {
            let raw = OperationValue::Array(self.operation.steps.clone()).to_string();
            crate::planner::pipeline_steps(Some(&raw))?;
            crate::engine_cli::settings_command(&["--settings-set".into(), format!("pipeline.steps={raw}")])?;
            self.operation.last_response = None;
            self.operation.result = "Media steps saved for future renders and watch jobs".into();
            return Ok(());
        }
        if key == "op:steps-open" { self.operation.list = Some("__steps".into()); return Ok(()); }
        if key == "op:steps-close" { self.operation.list = None; return Ok(()); }
        if let Some(page) = key.strip_prefix("op:steps-page:") {
            self.operation.steps_page = page.parse().map_err(|_| "Invalid step page")?;
            return Ok(());
        }
        if let Some(index) = key.strip_prefix("op:recording:") {
            let index = index.parse::<usize>().map_err(|_| "Invalid recording")?;
            let path = self.operation.last_response.as_ref()
                .filter(|_| self.operation.kind == "recording_recovery_prompt")
                .and_then(|r| r["recordings"][index]["path"].as_str())
                .ok_or("Choose an unfinished recording")?.to_owned();
            self.operation.fields.insert("path".into(), path);
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:jobs:") {
            self.operation.job_page = page.parse().map_err(|_| "Invalid page")?;
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("op:list:") {
            self.operation.list = Some(field.to_owned());
            self.operation.list_page = 0;
            self.operation.editing = "";
            self.operation.dynamic_editing.clear();
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:list-page:") {
            self.operation.list_page = page.parse().map_err(|_| "Invalid list page")?;
            return Ok(());
        }
        if let Some(column) = key.strip_prefix("op:cell:") {
            self.operation.dynamic_editing = format!("cell.{column}");
            return Ok(());
        }
        if let Some(column) = key.strip_prefix("op:column:") {
            let name = format!("cell.{column}");
            let current = self.operation.field(&name) == "true";
            self.operation.fields.insert(name, (!current).to_string());
            return Ok(());
        }
        if let Some(column) = key.strip_prefix("op:cell-choice:") {
            if let Some(list_field) = self.operation.list.clone() {
                if let Some((_, kind)) = list_columns(self.operation.kind, &list_field)
                    .into_iter()
                    .find(|(col, _)| *col == column)
                {
                    if let Some(opts) = kind.strip_prefix("choice:") {
                        let choices: Vec<&str> = opts.split(',').collect();
                        if !choices.is_empty() {
                            let name = format!("cell.{column}");
                            let cur = self.operation.field(&name);
                            let idx = choices.iter().position(|&c| c == cur).unwrap_or(0);
                            let next = choices[(idx + 1) % choices.len()];
                            self.operation.fields.insert(name, next.to_owned());
                            return Ok(());
                        }
                    }
                }
            }
            return Err("Unknown list choice".into());
        }
        if let Some(column) = key.strip_prefix("op:file:") {
            if let Some(path) = pick(self.win, false, "Choose media") {
                self.operation.fields.insert(
                    format!("cell.{column}"),
                    path.to_string_lossy().into_owned(),
                );
            }
            return Ok(());
        }
        if let Some(field) = self.operation.list.clone() {
            if field == "__steps" { return Err("Choose a media step action".into()); }
            if key == "op:row" {
                let mut row = serde_json::Map::new();
                for (name, kind) in list_columns(self.operation.kind, &field) {
                    let raw = self.operation.field(&format!("cell.{name}")).trim();
                    if raw.is_empty() {
                        continue;
                    }
                    let value = match kind {
                        "uint" => OperationValue::from(
                            raw.parse::<u64>().map_err(|_| format!("Invalid {name}"))?,
                        ),
                        "int" => OperationValue::from(raw.parse::<i64>().map_err(|_| format!("Invalid {name}"))?),
                        "float" => {
                            let number =
                                raw.parse::<f64>().map_err(|_| format!("Invalid {name}"))?;
                            if !number.is_finite() {
                                return Err(format!("Invalid {name}"));
                            }
                            OperationValue::from(number)
                        }
                        "bool" => OperationValue::Bool(raw == "true"),
                        _ => OperationValue::from(raw),
                    };
                    row.insert(name.to_owned(), value);
                }
                if matches!(self.operation.kind, "keyframe_motion" | "motion_graphics") {
                    let poses: &[(&str, &[&str])] = if self.operation.kind == "keyframe_motion" {
                        &[("position", &["position_x", "position_y"]), ("scale", &["scale_x", "scale_y"]), ("crop", &["crop_x", "crop_y", "crop_width", "crop_height"])]
                    } else { &[("start_position", &["start_x", "start_y"]), ("end_position", &["end_x", "end_y"]) ] };
                    for (name, fields) in poses {
                        let values: Vec<_> = fields.iter().filter_map(|field| row.remove(*field)).collect();
                        if !values.is_empty() {
                            if values.len() != fields.len() { return Err(format!("Complete {name} coordinates")); }
                            row.insert((*name).into(), OperationValue::Array(values));
                        }
                    }
                    if self.operation.kind == "motion_graphics" {
                        let start_position = row.remove("start_position");
                        let end_position = row.remove("end_position");
                        let start_opacity = row.remove("start_opacity");
                        let end_opacity = row.remove("end_opacity");
                        if start_position.is_some() || end_position.is_some() || start_opacity.is_some() || end_opacity.is_some() {
                            let mut first = serde_json::Map::new(); first.insert("frame".into(), 0.into());
                            let mut last = serde_json::Map::new();
                            let duration = row.get("end_frame").and_then(OperationValue::as_u64).unwrap_or(1).saturating_sub(row.get("start_frame").and_then(OperationValue::as_u64).unwrap_or(0));
                            last.insert("frame".into(), duration.saturating_sub(1).into());
                            if let Some(v) = start_position { first.insert("position".into(), v); }
                            if let Some(v) = end_position { last.insert("position".into(), v); }
                            if let Some(v) = start_opacity { first.insert("opacity".into(), v); }
                            if let Some(v) = end_opacity { last.insert("opacity".into(), v); }
                            row.insert("keyframes".into(), OperationValue::Array(vec![OperationValue::Object(first), OperationValue::Object(last)]));
                        }
                    }
                }
                if row.is_empty() {
                    return Err("Enter a row before adding it".into());
                }
                if self.operation.kind == "time_remap"
                    && matches!(field.as_str(), "speed_points" | "segments")
                {
                    let mut rows = self.operation.rows.get(&field).cloned().unwrap_or_default();
                    rows.push(OperationValue::Object(row.clone()));
                    let mut options = serde_json::Map::new();
                    options.insert(field.clone(), OperationValue::Array(rows));
                    crate::sound::validate_remap_options(&options)?;
                }
                self.operation
                    .rows
                    .entry(field)
                    .or_default()
                    .push(OperationValue::Object(row));
            } else if key == "op:row-undo" {
                self.operation.rows.entry(field).or_default().pop();
            } else if key == "op:row-close" {
                self.operation.list = None;
            } else {
                return Err("Finish editing the list first".into());
            }
            self.operation
                .fields
                .retain(|name, _| !name.starts_with("cell."));
            self.operation.dynamic_editing.clear();
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:kind:") {
            self.operation.picture_frame = None;
            self.operation.picture_open = false;
            self.operation.menu_frame = None;
            self.operation.menu_open = false;
            self.operation.preview_rendered = None;
            self.operation.preview_before = None;
            self.operation.preview_after = None;
            self.operation.preview_request = None;
            self.operation.preview_base_frames = (0, 0);
            self.operation.preview_frame_counts = (0, 0);
            self.operation.preview_bundle_rx = None;
            let operations = operation_names();
            let (index, selected) = operations
                .into_iter()
                .enumerate()
                .find(|(_, entry)| *entry == value)
                .ok_or("Unknown operation")?;
            if self.operation.kind == "output_projector" && selected != "output_projector" {
                // A projector source names a live target, not a path, and
                // must not reach another operation's source field.
                self.operation.source.clear();
            }
            self.operation.kind = selected;
            self.operation.choices_page = index / 4;
            self.operation.action_explicit = false;
            self.operation.action = if value == "transport_srt" {
                self.operation.role = "caller";
                "send"
            } else if value == "transport_rist" {
                self.operation.role = "caller";
                "inspect"
            } else if value == "dvd_nav" {
                "play"
            } else if value == "network_delivery" {
                "deliver"
            } else if value == "memory_budget"
                || value == "autopilot"
                || value == "library_catalog"
                || value == "per_app_audio"
                || value == "output_projector"
                || value == "audio_track_splitter"
                || value == "cd_rip"
                || value == "radio_recorder"
                || value == "podcast_manager"
                || value == "radio_hub"
                || value == "podcast_hub"
                || value == "audiobook_hub"
                || value == "recording_pause"
                || value == "live_chapter_markers"
                || value == "premiere_ingest"
                || value == "radio_podcast"
                || value == "stream_health"
                || value == "jpeg2000"
            {
                "status"
            } else if value == "recording_recovery_prompt" {
                "list"
            } else if value == "preview_viewport" || value == "dvd_remote" {
                "inspect"
            } else if value == "color_scopes" {
                "measure"
            } else if value == "spherical_video" {
                "preview"
            } else if value == "clip_color_match" {
                "analyze"
            } else if value == "timecode_slate" {
                "burn"
            } else if value == "captions" {
                "report"
            } else if value == "render_delay" {
                "set"
            } else if value == "legacy_intake" {
                "probe"
            } else if value == "streaming_outputs" || value == "restore_presets" || value == "scene_collections" {
                "list"
            } else if value == "disc_mastering" {
                "master_iso"
            } else if value == "midi_control" {
                "devices"
            } else {
                "render"
            };
            self.operation.fields.clear();
            // Defaults are hints only. Leaving a field untouched lets the
            // engine resolve current settings again at execution time.
            self.operation.remap_defaults = if matches!(value, "time_remap" | "spherical_video") {
                crate::engine_cli::operation_input(value, "{}", true)?
            } else {
                OperationValue::Null
            };
            self.operation.clip_defaults = if value == "clip_color_match" {
                let mut defaults = crate::engine_cli::operation_input(value, r#"{"action":"match"}"#, true)?;
                let lut = crate::engine_cli::operation_input(value, r#"{"action":"export_lut"}"#, true)?;
                defaults["lut_edge"] = lut["lut_edge"].clone();
                defaults
            } else {
                OperationValue::Null
            };
            self.operation.bool_defaults.clear();
            self.operation.configured_bools.clear();
            if value == "spherical_video" {
                self.operation.workers.clear();
                for name in ["write_metadata", "swapped_eyes", "stereo_half_size"] {
                    let enabled = self.operation.remap_defaults[name].as_bool().unwrap_or(name == "write_metadata");
                    self.operation.bool_defaults.insert(name.into(), enabled);
                }
            }
            if value == "midi_control" {
                // The feedback switch belongs to the mapping. The panel
                // shows it as on so an untouched request never switches the
                // feedback off.
                self.operation.bool_defaults.insert("enabled".into(), true);
                self.operation.bool_defaults.insert("lights".into(), true);
            }
            if value == "time_remap" {
                let cfr = self
                    .operation
                    .remap_defaults
                    .get("cfr")
                    .and_then(OperationValue::as_bool)
                    .unwrap_or(true);
                let preserve_alpha = self
                    .operation
                    .remap_defaults
                    .get("preserve_alpha")
                    .and_then(OperationValue::as_bool)
                    .unwrap_or(true);
                self.operation.bool_defaults.insert("cfr".into(), cfr);
                self.operation
                    .bool_defaults
                    .insert("preserve_alpha".into(), preserve_alpha);
            }
            if value == "disc_mastering" {
                let settings = crate::engine_cli::runtime_settings().unwrap_or_default();
                let verify = settings.get_bool("burn.verify_after_burn").unwrap_or(true);
                let finalize = settings.get_bool("burn.finalize_disc").unwrap_or(true);
                self.operation.bool_defaults.insert("verify_after_burn".into(), verify);
                self.operation.bool_defaults.insert("finalize_disc".into(), finalize);
                self.operation.bool_defaults.insert("include_menu".into(), true);
                self.operation.bool_defaults.insert("write_cdtext_binary".into(), true);
                self.operation.bool_defaults.insert("write_playlist".into(), true);
            }
            if value == "autopilot" {
                let defaults = crate::engine_cli::operation_input(value, "{}", true)?;
                self.operation.bool_defaults.insert("peer_access".into(), defaults["peer_access"] == true);
            }
            if matches!(
                value,
                "audio_restoration" | "audio_loudness" | "audio_mastering" | "audio_route"
            ) {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                let bools: &[&str] = match value {
                    "audio_restoration" => &["de_click", "de_hum", "denoise", "de_esser", "leveler"],
                    "audio_loudness" => &["dialogue", "limit", "downmix"],
                    "audio_mastering" => &["limit", "cleanup", "downmix"],
                    "audio_route" => &["downmix"],
                    _ => &[],
                };
                for &key in bools {
                    if origin != crate::settings_registry::Origin::BuiltInDefault && configured.get(key).is_some() {
                        self.operation.configured_bools.insert(key.into());
                    }
                    let fallback = key != "downmix";
                    self.operation
                        .bool_defaults
                        .insert(key.into(), configured[key].as_bool().unwrap_or(fallback));
                }
                if matches!(value, "audio_loudness" | "audio_mastering" | "audio_route") {
                    let (fmt_val, fmt_origin) = settings
                        .get_with_origin("audio.format")
                        .map_err(|e| e.to_string())?;
                    let fmt = if fmt_origin != crate::settings_registry::Origin::BuiltInDefault {
                        fmt_val.as_text().unwrap_or("auto").to_owned()
                    } else {
                        configured["format"].as_str().unwrap_or("auto").to_owned()
                    };
                    self.operation.fields.insert("format".into(), fmt);
                }
                if value == "audio_mastering" {
                    let arr = configured["arrangement"]
                        .as_str()
                        .unwrap_or("source")
                        .to_owned();
                    let lfe = configured["low_frequency"]
                        .as_str()
                        .unwrap_or("drop")
                        .to_owned();
                    self.operation.fields.insert("arrangement".into(), arr);
                    self.operation.fields.insert("low_frequency".into(), lfe);
                }
                if value == "audio_route" {
                    let (stem_val, stem_origin) = settings
                        .get_with_origin("audio.stem_format")
                        .map_err(|e| e.to_string())?;
                    let stem_fmt = if stem_origin != crate::settings_registry::Origin::BuiltInDefault {
                        stem_val.as_text().unwrap_or("auto").to_owned()
                    } else {
                        configured["stem_format"].as_str().unwrap_or("auto").to_owned()
                    };
                    self.operation.fields.insert("stem_format".into(), stem_fmt);
                }
            }
            if value == "hw_encoder_tuning" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                if origin != crate::settings_registry::Origin::BuiltInDefault
                    && configured.get("hardware").is_some()
                {
                    self.operation.configured_bools.insert("hardware".into());
                }
                self.operation.bool_defaults.insert(
                    "hardware".into(),
                    configured["hardware"].as_bool().unwrap_or(true),
                );
            }
            if value == "audio_track_splitter" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                for key in ["write_tags", "detect_fades"] {
                    let mut effective = configured[key].as_bool().unwrap_or(true);
                    let mut configured_any = origin != crate::settings_registry::Origin::BuiltInDefault
                        && configured.get(key).is_some();
                    let dotted_key = format!("audio_track_splitter.{key}");
                    if let Ok((dotted_val, dotted_origin)) = settings.get_with_origin(&dotted_key) {
                        if dotted_origin != crate::settings_registry::Origin::BuiltInDefault {
                            if let Some(flag) = dotted_val.as_bool() {
                                effective = flag;
                                configured_any = true;
                            }
                        }
                    }
                    if configured_any {
                        self.operation.configured_bools.insert(key.into());
                    }
                    self.operation.bool_defaults.insert(key.into(), effective);
                }
            }
            if value == "cd_rip" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                for (key, default_on) in [
                    ("write_tags", true),
                    ("write_track_sheet", true),
                    ("include_pregap", false),
                    ("overwrite", false),
                    ("jitter_correction", true),
                    ("abort_on_unrecoverable", false),
                ] {
                    let mut effective = configured[key].as_bool().unwrap_or(default_on);
                    let mut configured_any = origin != crate::settings_registry::Origin::BuiltInDefault
                        && configured.get(key).is_some();
                    let dotted_key = format!("cd_rip.{key}");
                    if let Ok((dotted_val, dotted_origin)) = settings.get_with_origin(&dotted_key) {
                        if dotted_origin != crate::settings_registry::Origin::BuiltInDefault {
                            if let Some(flag) = dotted_val.as_bool() {
                                effective = flag;
                                configured_any = true;
                            }
                        }
                    }
                    if configured_any {
                        self.operation.configured_bools.insert(key.into());
                    }
                    self.operation.bool_defaults.insert(key.into(), effective);
                }
            }
            if value == "vhs_calibration" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                for (key, default_on) in [("border", true), ("chroma", true), ("crop_border", false)] {
                    if origin != crate::settings_registry::Origin::BuiltInDefault
                        && configured.get(key).is_some()
                    {
                        self.operation.configured_bools.insert(key.into());
                    }
                    self.operation.bool_defaults.insert(
                        key.into(),
                        configured[key].as_bool().unwrap_or(default_on),
                    );
                }
            }
            if value == "legacy_intake" {
                self.operation.workers.clear();
                let defaults = crate::engine_cli::operation_input(value, "{}", true)?;
                for key in ["preserve_timecode", "strict_header_validation", "demux_extract_audio"] {
                    if let Some(enabled) = defaults[key].as_bool() {
                        self.operation.bool_defaults.insert(key.into(), enabled);
                    }
                }
            }
            if value == "vhs_restore" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                for (key, default_on) in [("chroma_alignment", true), ("clicks", true), ("dc", true)] {
                    if origin != crate::settings_registry::Origin::BuiltInDefault
                        && configured.get(key).is_some()
                    {
                        self.operation.configured_bools.insert(key.into());
                    }
                    self.operation.bool_defaults.insert(
                        key.into(),
                        configured[key].as_bool().unwrap_or(default_on),
                    );
                }
            }
            if value == "video_stabilizer" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let configured: OperationValue =
                    serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                let built_in = crate::settings_registry::OPERATIONS.iter()
                    .find(|row| row.0 == value).ok_or("Missing stabilisation settings")?.2;
                let mut defaults: OperationValue = serde_json::from_str(built_in)
                    .map_err(|e| e.to_string())?;
                if let (Some(fields), Some(saved)) = (defaults.as_object_mut(), configured.as_object()) {
                    fields.extend(saved.clone());
                }
                // This is an editable per-job default, just like the border
                // and estimator. Only explicit changes go into the payload.
                let key = "rolling_shutter";
                self.operation.bool_defaults.insert(key.into(), defaults[key].as_bool().unwrap_or(false));
                self.operation.remap_defaults = defaults;
            }
            if value == "restore_presets" {
                let settings = crate::engine_cli::runtime_settings()?;
                let saved = settings.get_text(value).map_err(|e| e.to_string())?;
                let (_, origin) = settings.get_with_origin(value).map_err(|e| e.to_string())?;
                let configured: OperationValue = serde_json::from_str(&saved).map_err(|e| e.to_string())?;
                if origin != crate::settings_registry::Origin::BuiltInDefault
                    && configured.get("ask").is_some()
                {
                    self.operation.configured_bools.insert("ask".into());
                }
                let default_ask = configured["ask"]
                    .as_bool()
                    .or_else(|| configured["ai_refine"].as_bool())
                    .or_else(|| settings.get_bool("restore_presets.ai_refine").ok())
                    .unwrap_or(false);
                self.operation.bool_defaults.insert("ask".into(), default_ask);
            }
            if value == "per_app_audio" {
                // This operation always starts with application audio. Leave
                // the global source used by system recordings untouched.
                let settings = crate::engine_cli::runtime_settings()?;
                self.operation.output.clear();
                let fields = &mut self.operation.fields;
                fields.insert("audio_source".into(), "per_application".into());
                fields.insert("match_priority".into(), "executable".into());
                let mode = settings.get_text("capture.per_app_audio_mode").map_err(|e| e.to_string())?;
                // A saved exclude_tree was PID-only before explicit mix exclusion
                // existed. Never broaden a saved recording to unrelated programs.
                fields.insert("mode".into(), if mode == "exclude_tree" { "single_pid".into() } else { mode });
                let format = settings.get_text("capture.per_app_audio_format").map_err(|e| e.to_string())?;
                fields.insert("format".into(), format);
                for (field, setting) in [
                    ("bit_depth", "capture.per_app_audio_bit_depth"),
                    ("default_bitrate", "capture.per_app_audio_bitrate_kbps"),
                ] {
                    let n = settings.get_int(setting).map_err(|e| e.to_string())?;
                    fields.insert(field.into(), n.to_string());
                }
                let sample_rate = settings
                    .get_int("capture.per_app_audio_sample_rate_hz")
                    .map_err(|e| e.to_string())?;
                if sample_rate > 0 {
                    fields.insert("sample_rate".into(), sample_rate.to_string());
                }
                let channel_layout = settings
                    .get_text("capture.per_app_audio_channel_layout")
                    .map_err(|e| e.to_string())?;
                fields.insert("channel_layout".into(), channel_layout);
                let channels = settings
                    .get_int("capture.per_app_audio_channels")
                    .map_err(|e| e.to_string())?;
                if channels > 0 {
                    fields.insert("channels".into(), channels.to_string());
                }
                let mute = settings.get_bool("capture.mute_speakers_while_recording")
                    .map_err(|e| e.to_string())?;
                self.operation.bool_defaults.insert("mute_speakers".into(), mute);
            }
            if value == "dvd_nav" { self.operation.fields.insert("title".into(), "1".into()); }
            if value == "dvd_remote" {
                self.operation.last_remote_key = None;
                self.operation.fields.insert("keymap".into(), "load".into());
                self.operation.fields.insert("window".into(), "open".into());
                let defaults = crate::engine_cli::operation_input(value, "{}", true)?;
                for key in ["auto_skip_warnings", "resume_last_position"] {
                    self.operation.bool_defaults.insert(key.into(), defaults[key] == true);
                }
                self.operation.remote_repeat_ms = defaults["repeat_delay_ms"].as_u64()
                    .unwrap_or(crate::settings_registry::DVD_REMOTE_REPEAT_DELAY_MS as u64);
            }
            if value == "output_projector" {
                // A projector source names a live target, not a file, and a
                // frame is written to a path of the user's own. Start from
                // the engine's own defaults so a path typed for another
                // operation never reaches a projector.
                self.operation.source = "program".to_owned();
                self.operation.output.clear();
                let settings = crate::engine_cli::runtime_settings()?;
                let mode = settings
                    .get_text("output_projector.default_mode")
                    .map_err(|e| e.to_string())?;
                self.operation.fields.insert("default_mode".into(), mode.clone());
                // The projector opens with the saved mode, so the panel
                // shows that mode selected and sends it, rather than
                // leaving the operator to guess which one will be used.
                if matches!(mode.as_str(), "fullscreen" | "windowed") {
                    self.operation.fields.insert("mode".into(), mode);
                }
                for (field, key) in [
                    ("default_monitor", "output_projector.default_monitor"),
                    (
                        "default_window_width",
                        "output_projector.default_window_width",
                    ),
                    (
                        "default_window_height",
                        "output_projector.default_window_height",
                    ),
                ] {
                    let value = settings.get_int(key).map_err(|e| e.to_string())?;
                    self.operation
                        .fields
                        .insert(field.into(), value.to_string());
                }
                // The switches show the saved configuration. They are sent
                // only once the operator changes one, so an untouched
                // request never rewrites a saved setting.
                for (field, key) in [
                    ("always_on_top", "output_projector.always_on_top"),
                    (
                        "save_projectors_on_exit",
                        "output_projector.save_projectors_on_exit",
                    ),
                    ("hide_cursor", "output_projector.hide_cursor"),
                    (
                        "preserve_aspect_ratio",
                        "output_projector.preserve_aspect_ratio",
                    ),
                ] {
                    let value = settings.get_bool(key).map_err(|e| e.to_string())?;
                    self.operation.bool_defaults.insert(field.into(), value);
                }
                // The open action reads the same two switches under the
                // names it uses. They show the saved value, so the operator
                // sees what the projector will do, and stay editable, so one
                // open can differ from the saved setting.
                let save_on_exit = settings
                    .get_bool("output_projector.save_projectors_on_exit")
                    .map_err(|e| e.to_string())?;
                let aspect_locked = settings
                    .get_bool("output_projector.preserve_aspect_ratio")
                    .map_err(|e| e.to_string())?;
                self.operation
                    .bool_defaults
                    .insert("save_on_exit".into(), save_on_exit);
                self.operation
                    .bool_defaults
                    .insert("aspect_locked".into(), aspect_locked);
            }
            if value == "layout_scaling" { self.operation.fields.insert("action".into(), "profile".into()); }
            self.operation.rows.clear();
            self.operation.job_page = 0;
            self.operation.queue_updates = None;
            self.operation.refreshing = false;
            self.operation.height.clear();
            self.operation.bitrate.clear();
            if value == "photo_slideshow" {
                self.operation.output.clear();
                let controls = if self.is_professional() { "professional" } else { "auto" };
                self.operation.fields.insert("controls".into(), controls.into());
                let options = crate::engine_cli::operation_input(value, "{}", true)?;
                for (key, v) in options.as_object().into_iter().flatten() {
                    let text = v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_string());
                    if let Some(field) = self.operation.field_mut(key) { *field = text; }
                }
            }
            if value == "streaming_outputs" {
                self.operation.id.clear();
            }
            self.operation.editing = "";
            self.operation.last_response = None;
            self.operation.preview = None;
            self.operation.progress = None;
            self.operation.progress_rx = None;
            self.operation.result.clear();
            self.operation.field_page = 0;
            self.operation.dynamic_editing.clear();
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:fields:") {
            self.operation.field_page = page.parse::<usize>().map_err(|_| "Invalid field page")?;
            if self.operation.kind == "per_app_audio" {
                self.operation.editing = "";
                self.operation.dynamic_editing.clear();
            }
            return Ok(());
        }
        if let Some(page) = key.strip_prefix("op:page:") {
            let page = page
                .parse::<usize>()
                .map_err(|_| "Invalid operation page")?;
            let operations = operation_names();
            let count = operations.len();
            let clamped = page.min(count.saturating_sub(1) / 4);
            self.operation.choices_page = clamped;
            let start = clamped * 4;
            let end = (start + 4).min(count);
            if !operations[start..end].contains(&self.operation.kind) {
                if let Some(&first) = operations.get(start) {
                    self.operation_action(&format!("op:kind:{first}"))?;
                }
            }
            return Ok(());
        }
        if let Some(rest) = key.strip_prefix("op:choice:") {
            let (field, choice) = rest.split_once(':').ok_or("Invalid choice")?;
            if self.operation.kind == "premiere_ingest" && field == "frame_rate" {
                if !crate::premiere_ingest::FRAME_RATE_CHOICES.contains(&choice) {
                    return Err("Unknown choice".into());
                }
                self.operation
                    .fields
                    .insert(field.to_owned(), choice.to_owned());
                return Ok(());
            }
            let spec = widget_list(self.operation.kind, "fields")
                .into_iter()
                .find(|s| s.starts_with(&format!("{field}:choice:")))
                .ok_or("Unknown choice field")?;
            if !spec
                .splitn(3, ':')
                .nth(2)
                .unwrap_or("")
                .split('|')
                .any(|v| v == choice)
            {
                return Err("Unknown choice".into());
            }
            self.operation
                .fields
                .insert(field.to_owned(), choice.to_owned());
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("op:toggle:") {
            if !widget_list(self.operation.kind, "fields")
                .into_iter()
                .any(|s| s == format!("{field}:bool"))
            {
                return Err("Unknown toggle".into());
            }
            if self.operation.configured_bools.contains(field) {
                self.operation.last_response = None;
                self.operation.result = format!("{field} is set in saved operation settings; change that setting to edit it here");
                return Ok(());
            }
            if self.operation.kind == "autopilot" && field == "constant_frame_rate"
                && self.operation.field(field) == "false"
            {
                self.operation.fields.remove(field);
                return Ok(());
            }
            let next = if self.operation.effective_bool(field) {
                "false"
            } else {
                "true"
            };
            self.operation
                .fields
                .insert(field.to_owned(), next.to_owned());
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:action:") {
            if self.operation.kind == "preview_viewport" {
                if !widget_list(self.operation.kind, "actions").contains(&value) {
                    return Err("Unknown viewport action".into());
                }
                self.operation.last_response = None;
                self.operation.result.clear();
                self.operation.picture_open = false;
            }
            if self.operation.kind == "autopilot" {
                // A new action must not inherit execution consent or override a
                // reviewed proposal with fields from a previous request.
                if self.operation.action != value {
                    let last = self.operation.last_response.as_ref();
                    let id = last.filter(|r| r["status"] == "pending_acceptance")
                        .and_then(|r| r["proposal_id"].as_str()).map(str::to_owned);
                    let subject = last.and_then(|r| r["subject"].as_str()).map(str::to_owned);
                    self.operation.fields.clear();
                    self.operation.output.clear();
                    if value == "accept" {
                        if let Some(id) = id {
                            self.operation.fields.insert("proposal_id".into(), id);
                        }
                    } else if value == "execute" {
                        if let Some(subject) = subject {
                            self.operation.source.clear();
                            self.operation.fields.insert("subject".into(), subject);
                        }
                    }
                }
                self.operation.last_response = None;
                self.operation.result.clear();
            } else if self.operation.kind == "per_app_audio" && self.operation.action != value {
                self.operation.fields.remove("overwrite");
                self.operation.last_response = None;
                self.operation.result.clear();
            }
            self.operation.editing = "";
            self.operation.dynamic_editing.clear();
            self.operation.picture_frame = None;
            self.operation.preview = None;
            self.operation.progress = None;
            self.operation.field_page = 0;
            self.operation.job_page = 0;
            match value {
                "listen" | "live-receive" => self.operation.role = "listener",
                "send" | "live-send" => self.operation.role = "caller",
                _ => {}
            }
            self.operation.action = match value {
                "send" => "send",
                "receive" => "receive",
                "listen" => "listen",
                "live-send" => "live-send",
                "live-receive" => "live-receive",
                "render" => "render",
                "submit" => "submit",
                "run" => "run",
                "status" => "status",
                "cancel" => "cancel",
                "list" => "list",
                "show" => "show",
                "plan" => "plan",
                "apply" => "apply",
                "watch" => "watch",
                "watch_start" => "watch_start",
                "watch_status" => "watch_status",
                "watch_stop" => "watch_stop",
                "list_sessions" => "list_sessions",
                "play" => "play",
                "menu_picture" if self.operation.kind == "dvd_nav" => "menu_picture",
                "propose" if self.operation.kind == "autopilot" => "propose",
                "accept" if self.operation.kind == "autopilot" => "accept",
                "execute" if self.operation.kind == "autopilot" => "execute",
                "undo" if self.operation.kind == "autopilot" => "undo",
                "inspect" if self.operation.kind == "dvd_remote" => "inspect",
                "press" if self.operation.kind == "dvd_remote" => "press",
                "jump" if self.operation.kind == "dvd_remote" => "jump",
                "keymap" if self.operation.kind == "dvd_remote" => "keymap",
                "frame" if self.operation.kind == "dvd_remote" => "frame",
                "window" if self.operation.kind == "dvd_remote" => "window",
                "summary" => "summary",
                "deliver" => "deliver",
                "verify" => "verify",
                "recover" => "recover",
                "configure" => "configure",
                "policy" => "policy",
                "reserve" => "reserve",
                "ceiling" => "ceiling",
                "load" => "load",
                "unload" => "unload",
                "touch" => "touch",
                "scan" => "scan",
                "report" => "report",
                "save" => "save",
                "keep_partial" => "keep_partial",
                "discard" => "discard",
                "restore" => "restore",
                "measure" => "measure",
                "grade" => "grade",
                "export_lut" => "export_lut",
                "targets" => "targets",
                "open" => "open",
                "render_frame" => "render_frame",
                "close" => "close",
                "close_all" => "close_all",
                "analyze" => "analyze",
                "split" => "split",
                "tag" => "tag",
                // The captions operation's own actions: every one of them
                // reads a real caption file or a real media file and, except
                // for the report, writes a real caption file back.
                "convert" => "convert",
                "conform" => "conform",
                "shift" => "shift",
                "fix_overlaps" => "fix_overlaps",
                "layout" => "layout",
                "decode_cea" => "decode_cea",
                "add" => "add",
                "remove" => "remove",
                "fanout" => "fanout",
                "rate_step" => "rate_step",
                "reconnect" => "reconnect",
                "record_template" => "record_template",
                "vcam" => "vcam",
                "hotkey" => "hotkey",
                "pause" => "pause",
                "resume" => "resume",
                "toggle" => "toggle",
                "add_marker" => "add_marker",
                "list_markers" => "list_markers",
                "rename_marker" => "rename_marker",
                "remove_marker" => "remove_marker",
                "split_now" => "split_now",
                "embed_chapters" => "embed_chapters",
                "start" => "start",
                "stop" => "stop",
                "sessions" => "sessions",
                "connect" => "connect",
                "disconnect" => "disconnect",
                _ => match widget_list(self.operation.kind, "actions")
                    .into_iter()
                    .find(|action| *action == value)
                {
                    Some(action) => action,
                    None => return Err("Unknown action".into()),
                },
            };
            self.operation.action_explicit = true;
            return Ok(());
        }
        if let Some(cmd) = key.strip_prefix("op:jpeg2000:") {
            let op_action = crate::jpeg2000_widgets::command_to_operation_action(cmd)
                .ok_or_else(|| format!("Unknown jpeg2000 widget command '{cmd}'"))?;
            self.operation.kind = "jpeg2000";
            self.operation.action = op_action;
            self.operation.action_explicit = true;
            self.operation.field_page = 0;
            if !self.operation.source.trim().is_empty() {
                return self.action("op:execute");
            }
            self.operation.editing = "source";
            self.operation.dynamic_editing.clear();
            let view = crate::jpeg2000_widgets::Jpeg2000WidgetView::from_config(
                &crate::jpeg2000::Jpeg2000Config::default(),
            );
            self.operation.last_response = None;
            self.operation.result = view.render_lines().join("\n");
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:role:") {
            self.operation.role = match value {
                "caller" => "caller",
                "listener" => "listener",
                "rendezvous" => "rendezvous",
                _ => return Err("Unknown role".into()),
            };
            return Ok(());
        }
        if let Some(value) = key.strip_prefix("op:field:") {
            self.operation.dynamic_editing.clear();
            self.operation.editing = match value {
                "source" => "source",
                "output" => "output",
                "bind" => "bind",
                "peer" => "peer",
                "id" => "id",
                "workers" => "workers",
                "bitrate_kbps" => "bitrate_kbps",
                "height" => "height",
                "timeout_ms" => "timeout_ms",
                _ => {
                    if widget_list(self.operation.kind, "fields")
                        .iter()
                        .any(|s| s.split(':').next() == Some(value))
                    {
                        self.operation.fields.entry(value.to_owned()).or_default();
                        self.operation.editing = "";
                        // Dynamic fields receive keyboard text through a separate focus key.
                        self.operation.dynamic_editing = value.to_owned();
                        return Ok(());
                    }
                    return Err("Unknown field".into());
                }
            };
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("op:pick:") {
            let is_path = widget_list(self.operation.kind, "fields")
                .iter()
                .any(|spec| *spec == format!("{field}:path"));
            if !is_path {
                return Err("Unknown path field".into());
            }
            let clip_report = self.operation.kind == "clip_color_match" && field == "report";
            let color_report = clip_report || (self.operation.kind == "color_scopes" && field == "report");
            let timecode_report = self.operation.kind == "timecode_slate" && field == "report";
            let movie = matches!(self.operation.kind, "photo_slideshow" | "video_stabilizer") && field == "output";
            let folder = color_report || timecode_report || movie || matches!(
                field,
                "directory" | "folder" | "source_folder" | "search_folder" | "relink_search_folder" | "root" | "destination" | "stems_dir" | "output_dir"
            )
                || (self.operation.kind == "dvd_nav" && field == "source")
                || (self.operation.kind == "network_delivery" && field == "output")
                || (self.operation.kind == "dvd_remote" && field == "source")
                || (self.operation.kind == "media_organizer" && field == "output" && !self.operation.field("source_folder").is_empty());
            let title = if movie {
                "Choose the movie folder".into()
            } else if color_report || timecode_report {
                "Choose the report folder".into()
            } else {
                format!("Choose {field}")
            };
            if let Some(mut path) = pick(self.win, folder, &title) {
                if self.operation.kind == "video_stabilizer" && movie {
                    let stem = std::path::Path::new(&self.operation.source).file_stem()
                        .and_then(|s| s.to_str()).unwrap_or("Video");
                    path.push(format!("{stem}-stabilised.mp4"));
                } else if movie {
                    let mov = self.operation.field("container") == "mov"
                        || self.operation.field("codec") == "prores";
                    path.push(if mov { "Slideshow.mov" } else { "Slideshow.mp4" });
                }
                if let Some(target) = self.operation.field_mut(field) {
                    if color_report || timecode_report {
                        let stem = if timecode_report {
                            "timecode-slate-report"
                        } else if clip_report {
                            "clip-match-report"
                        } else {
                            "color-report"
                        };
                        let mut candidate = path.join(format!("{stem}.json"));
                        let mut index = 1usize;
                        while std::fs::symlink_metadata(&candidate).is_ok() {
                            candidate = path.join(format!("{stem}-{index}.json"));
                            index += 1;
                        }
                        *target = candidate.to_string_lossy().into_owned();
                    } else {
                        *target = path.to_string_lossy().into_owned();
                    }
                }
            }
            return Ok(());
        }
        if key == "op:preview" && self.operation.preview.is_some() {
            self.operation.previewing = true;
            self.preview();
            return Ok(());
        }
        if key == "op:execute" {
            self.operation.preview = None;
            self.operation.last_response = None;
            self.operation.progress = None;
            self.operation.progress_rx = None;
            self.operation.picture_frame = None;
            self.operation.picture_open = false;
            self.operation.menu_frame = None;
            self.operation.menu_open = false;
            self.operation.preview_rendered = None;
            self.operation.preview_before = None;
            self.operation.preview_after = None;
            self.operation.preview_request = None;
            self.operation.preview_base_frames = (0, 0);
            self.operation.preview_frame_counts = (0, 0);
            self.operation.preview_bundle_rx = None;
            let payload = match self.operation.payload() {
                Ok(payload) => payload,
                Err(e) => {
                    self.operation.preview = None;
                    self.operation.last_response = None;
                    self.operation.picture_frame = None;
                    self.operation.job_page = 0;
                    self.operation.result = format!("Error: {e}");
                    return Ok(());
                }
            };
            let name = self.operation.kind.to_string();
            if name == "per_app_audio" {
                // A retry must never silently replace a completed recording.
                self.operation.fields.remove("overwrite");
            }
            let (tx, rx) = mpsc::channel();
            self.operation.receiver = Some(rx);
            self.operation.running = true;
            self.operation.refreshing = false;
            self.operation.result = "Running…".into();
            if name == "photo_slideshow" {
                let progress = std::sync::Arc::new(crate::photo_slideshow::Progress::default());
                self.operation.movie = Some(progress.clone());
                thread::spawn(move || {
                    let _ = tx.send(crate::engine_cli::gui_photo_slideshow(&payload, &progress));
                });
            } else if name == "disc_mastering" {
                let (prog_tx, prog_rx) = mpsc::channel();
                self.operation.progress_rx = Some(prog_rx);
                thread::spawn(move || {
                    let result = crate::engine_cli::gui_disc_mastering(&payload, &mut |p| {
                        let _ = prog_tx.send(p);
                    });
                    let _ = tx.send(result);
                });
            } else if name == "preview_viewport" {
                let (bundle_tx, bundle_rx) = mpsc::channel();
                self.operation.preview_bundle_rx = Some(bundle_rx);
                self.operation.picture_result = None;
                thread::spawn(move || {
                    let result = crate::engine_cli::operation_input(&name, &payload, true)
                        .and_then(|input| {
                            crate::engine_cli::sync_memory_budget_settings()?;
                            let source_path = input
                                .get("source")
                                .or_else(|| input.get("source_a"))
                                .and_then(OperationValue::as_str)
                                .map(PathBuf::from);
                            let split_ratio = input
                                .get("split_ratio")
                                .or_else(|| input.get("split_compare_ratio"))
                                .and_then(OperationValue::as_f64)
                                .unwrap_or(0.5);
                            let checkerboard = input
                                .get("checkerboard_alpha")
                                .and_then(OperationValue::as_bool)
                                .unwrap_or(false);
                            let out = crate::preview_viewport::operation_with_views(&input)?;
                            let crate::preview_viewport::PreviewOperationOutput {
                                receipt,
                                rendered,
                                before,
                                after,
                            } = out;
                            if let Some(frame) = rendered {
                                let frame_w = frame.width;
                                let frame_h = frame.height;
                                let initial_frame = frame.media.frame_index;
                                let media_a = before
                                    .as_ref()
                                    .map(|f| &f.media)
                                    .unwrap_or(&frame.media);
                                let media_b = after
                                    .as_ref()
                                    .map(|f| &f.media)
                                    .unwrap_or(&frame.media);
                                let base_frame_a = media_a.frame_index;
                                let base_frame_b = media_b.frame_index;
                                let frame_count_a = media_a.frame_count.max(1);
                                let frame_count_b = media_b.frame_count.max(1);
                                let max_frames = frame_count_a.max(frame_count_b);
                                let mut picture = frame.media.to_picture(frame.width, frame.height);
                                let max_dur = media_a
                                    .duration_ms
                                    .max(media_b.duration_ms)
                                    .max(picture.duration_ms);
                                picture.duration_ms =
                                    max_dur.max(picture.cadence.time_at(max_frames));
                                let meta_line = format!(
                                    "{} ({}, {}-bit) · {} × {} · frame {}/{} · {}",
                                    frame.media.container.to_uppercase(),
                                    frame.media.codec,
                                    frame.bit_depth,
                                    frame.width,
                                    frame.height,
                                    frame.media.frame_index + 1,
                                    frame.media.frame_count.max(1),
                                    frame.media.timecode
                                );
                                let unreserved = before
                                    .as_ref()
                                    .map_or(0, |f| f.unreserved_resident_bytes())
                                    .saturating_add(
                                        after.as_ref().map_or(0, |f| f.unreserved_resident_bytes()),
                                    );
                                let rendered_xrgb =
                                    frame.to_xrgb_with_checkerboard_leased(checkerboard, unreserved)?;
                                drop(frame);
                                let before_xrgb = before.and_then(|f| {
                                    let other =
                                        unreserved.saturating_sub(f.unreserved_resident_bytes());
                                    f.to_xrgb_with_checkerboard_leased(checkerboard, other).ok()
                                });
                                let after_xrgb = after.and_then(|f| {
                                    let other =
                                        unreserved.saturating_sub(f.unreserved_resident_bytes());
                                    f.to_xrgb_with_checkerboard_leased(checkerboard, other).ok()
                                });
                                let mut replay_request = input.clone();
                                if let Some(obj) = replay_request.as_object_mut() {
                                    obj.remove("output");
                                }
                                let rgb_bytes = rendered_xrgb.len().saturating_mul(3);
                                let rgb_lease =
                                    disc_library::preview_media_io::reserve_preview_memory(
                                        rgb_bytes,
                                        0,
                                    )?;
                                let mut rgb_composited = Vec::new();
                                rgb_composited
                                    .try_reserve_exact(rgb_bytes)
                                    .map_err(|e| format!("Cannot allocate preview: {e}"))?;
                                for &px in rendered_xrgb.iter() {
                                    rgb_composited.push(((px >> 16) & 0xff) as u8);
                                    rgb_composited.push(((px >> 8) & 0xff) as u8);
                                    rgb_composited.push((px & 0xff) as u8);
                                }
                                let _ = bundle_tx.send(OperationPreviewBundle {
                                    frame: OperationFrame {
                                        width: frame_w as usize,
                                        height: frame_h as usize,
                                        channels: 3,
                                        pixels: rgb_composited,
                                        _memory_lease: Some(rgb_lease),
                                    },
                                    picture,
                                    before_xrgb,
                                    after_xrgb,
                                    rendered_xrgb,
                                    source_path,
                                    request: replay_request,
                                    base_frame_a,
                                    base_frame_b,
                                    frame_count_a,
                                    frame_count_b,
                                    initial_frame,
                                    split_ratio,
                                    meta_line,
                                });
                            }
                            Ok(receipt)
                        });
                    let _ = tx.send(result);
                });
            } else if name == "dvd_nav" && self.operation.action == "menu_picture" {
                let (frame_tx, frame_rx) = mpsc::channel();
                self.operation.picture_result = Some(frame_rx);
                thread::spawn(move || {
                    let result = crate::engine_cli::operation_input(&name, &payload, true)
                        .and_then(|input| crate::dvd_nav::menu_preview(&input))
                        .map(|(receipt, width, height, rgba)| {
                            let _ = frame_tx.send(OperationFrame {
                                width,
                                height,
                                channels: 4,
                                pixels: rgba,
                                _memory_lease: None,
                            });
                            receipt
                        });
                    let _ = tx.send(result);
                });
            } else if name == "dvd_remote" {
                let (frame_tx, frame_rx) = mpsc::channel();
                self.operation.menu_result = Some(frame_rx);
                thread::spawn(move || {
                    let result = crate::engine_cli::gui_dvd_remote_with_frame(&payload).map(
                        |(report, frame)| {
                            if let Some(frame) = frame {
                                let _ = frame_tx.send(MenuFrame {
                                    width: frame.width,
                                    height: frame.height,
                                    rgba: frame.rgba,
                                    _preview_lease: None,
                                });
                            }
                            report
                        },
                    );
                    let _ = tx.send(result);
                });
            } else if !crate::settings_registry::OPERATIONS
                .iter()
                .any(|entry| entry.0 == name)
                || name == "hotkey_macros"
                || name == "capture_studio_widgets"
            {
                let input =
                    serde_json::from_str::<OperationValue>(&payload).map_err(|e| e.to_string())?;
                self.mcp.studio_action(name, input, tx);
            } else {
                thread::spawn(move || {
                    let _ = tx.send(crate::engine_cli::gui_operation(&name, &payload));
                });
            }
            return Ok(());
        }
        Err("Unknown operation control".into())
    }
    fn operation_field(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, key: &str, label: &str) {
        c.txt(x, y, w, label, 14, true, SOFT);
        let active = self.operation.editing == key || self.operation.dynamic_editing == key;
        let value = self.operation.field(key).to_string();
        let hint = if self.operation.kind == "spherical_video" {
            let saved = &self.operation.remap_defaults[key];
            match key {
                "height" | "width" | "fps" if saved.as_f64().unwrap_or_default() == 0.0 => "Source".into(),
                "workers" | "bitrate_kbps" if saved.as_u64().unwrap_or_default() == 0 => "Automatic".into(),
                _ if saved.is_number() => format!("Default   {saved}"),
                "view_fov" => "90 degrees".into(),
                _ => "Click to enter".into(),
            }
        } else if self.operation.kind == "video_stabilizer" {
            let default = &self.operation.remap_defaults[key];
            match key {
                "source" => "MP4, MOV, MKV or AVI".into(),
                "output" => "New MP4, MOV or MKV path".into(),
                "workers" if default == 0 => "Automatic (0)".into(),
                "audio_bitrate_kbps" if default == 0 => "Automatic (0)".into(),
                _ if default.is_number() => format!("Default   {default}"),
                _ => "Click to enter".into(),
            }
        } else if self.operation.kind == "time_remap" {
            let defaults = &self.operation.remap_defaults;
            match key {
                "speed" if defaults["speed_points"].is_array() || defaults["segments"].is_array() => {
                    "Saved curve".to_owned()
                }
                _ if defaults[key].is_number() => format!("Default   {}", defaults[key]),
                _ if defaults[key].as_str().is_some_and(|s| !s.is_empty()) => {
                    format!("Default   {}", defaults[key].as_str().unwrap_or_default())
                }
                "search_radius"
                | "window_radius"
                | "bitrate_kbps"
                | "max_bitrate_kbps"
                | "audio_bitrate_kbps"
                | "keyframe_interval"
                | "target_fps" => "Automatic".to_owned(),
                "audio_sync_max_offset_ms" => "Uncapped (0)".to_owned(),
                "audio_resync_horizon_ms" => "Default   5000".to_owned(),
                _ => "Click to enter".to_owned(),
            }
        } else if self.operation.kind == "clip_color_match" {
            match &self.operation.clip_defaults[key] {
                OperationValue::Number(value) => format!("Default   {value}"),
                OperationValue::String(value) => format!("Default   {value}"),
                OperationValue::Array(names) => names.iter().filter_map(OperationValue::as_str)
                    .collect::<Vec<_>>().join(", "),
                _ => "Click to enter".to_owned(),
            }
        } else if self.operation.kind == "premiere_ingest" && key == "frame_rate" {
            "Source or fps (e.g. 24)".to_owned()
        } else {
            "Click to enter".to_owned()
        };
        let path_field = widget_list(self.operation.kind, "fields")
            .iter()
            .any(|spec| *spec == format!("{key}:path"));
        let browse = path_field && (key != "output" || matches!(self.operation.kind, "photo_slideshow" | "video_stabilizer"));
        let rate_presets = self.operation.kind == "premiere_ingest" && key == "frame_rate";
        let entry_width = if browse || rate_presets {
            w - 76
        } else {
            w
        };
        self.btn(
            c,
            x,
            y + 22,
            entry_width,
            35,
            &format!("op:field:{key}"),
            if value.is_empty() {
                &hint
            } else if key == "passphrase" || key == "stream_key" {
                "••••••••"
            } else {
                &value
            },
            if active { 2 } else { 0 },
        );
        if active {
            let shown = if value.is_empty() {
                ""
            } else if key == "passphrase" || key == "stream_key" {
                "••••••••"
            } else {
                &value
            };
            self.record_text_caret(
                c,
                x,
                y + 22,
                entry_width,
                35,
                x + 4,
                y + 22,
                (entry_width - 8).max(20),
                35,
                shown,
                13,
                true,
                true,
            );
        }
        if browse {
            self.btn(
                c,
                x + w - 70,
                y + 22,
                70,
                35,
                &format!("op:pick:{key}"),
                "Browse",
                0,
            );
        } else if rate_presets {
            let presets = crate::premiere_ingest::FRAME_RATE_CHOICES;
            let next = presets
                .iter()
                .position(|&option| option == value)
                .map_or(0, |i| (i + 1) % presets.len());
            self.btn(
                c,
                x + w - 70,
                y + 22,
                70,
                35,
                &format!("op:choice:frame_rate:{}", presets[next]),
                "Preset ›",
                0,
            );
        }
    }
    fn draw_audio_sessions(&mut self, c: &mut Canvas, x: i32, y: i32, width: i32, bottom: i32) {
        let Some(sessions) = self.operation.last_response.as_ref()
            .and_then(|v| v["sessions"].as_array())
        else { return };
        let per_page = ((bottom - y - 40) / 38).max(1) as usize;
        let count = audio_session_choices(sessions).count();
        let page = self.operation.job_page.min(count.saturating_sub(1) / per_page);
        let rows: Vec<_> = audio_session_choices(sessions).skip(page * per_page).take(per_page)
            .map(|(index, window)| {
                let session = &sessions[index];
                if let Some(n) = window {
                    let key = session["windows"][n]["window"].as_str().unwrap_or_default();
                    return (format!("op:audio-session:{index}:window:{n}"), format!("Window  ·  {key}"), None);
                }
                let action = match audio_session_pid(session) {
                    Some(_) => format!("op:audio-session:{index}"),
                    None => String::new(),
                };
                let app = session["executable"].as_str().filter(|s| !s.is_empty())
                    .map(|_| format!("op:audio-session:{index}:executable"));
                (action, audio_session_label(session), app)
            })
            .collect();
        let heading = if count == 0 {
            "No active audio sessions found.".to_owned()
        } else {
            format!("Choose a process, executable or window  ·  Page {} of {}", page + 1, count.div_ceil(per_page))
        };
        c.txt(x + 24, y, width - 224, &heading, 14, true, WHITE);
        if page > 0 {
            self.btn(c, x + width - 178, y, 70, 32, &format!("op:jobs:{}", page - 1), "Back", 0);
        }
        if (page + 1) * per_page < count {
            self.btn(c, x + width - 100, y, 70, 32, &format!("op:jobs:{}", page + 1), "Next", 0);
        }
        for (i, (action, label, app)) in rows.iter().enumerate() {
            let top = y + 40 + i as i32 * 38;
            let row_width = if app.is_some() { width - 182 } else { width - 48 };
            self.btn(c, x + 24, top, row_width, 33, action, label, 0);
            if let Some(action) = app {
                self.btn(c, x + width - 150, top, 126, 33, action, "By executable", 0);
            }
        }
    }
    fn draw_operations_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        if let Some(rx) = &self.operation.color_preview_rx {
            let completed = match rx.try_recv() {
                Ok(value) => Some(value),
                Err(mpsc::TryRecvError::Disconnected) => Some(Err("Preview stopped unexpectedly".into())),
                Err(mpsc::TryRecvError::Empty) => None,
            };
            if let Some(result) = completed {
                self.operation.color_preview_rx = None;
                if self.operation.color_preview_key == self.operation.color_preview_pending {
                    match result {
                        Ok(frames) => { self.operation.color_frames = Some(frames); self.operation.color_preview_error.clear(); }
                        Err(error) => { self.operation.color_frames = None; self.operation.color_preview_error = error; }
                    }
                } else {
                    self.operation.color_preview_key.clear();
                }
            }
        }
        // At most one decode is active. Discard obsolete replies and coalesce
        // edits into the latest valid request, including changes of source.
        let request = (self.operation.kind == "color_scopes" && self.operation.action == "grade")
            .then(|| self.operation.payload().ok())
            .flatten()
            .and_then(|payload| serde_json::from_str::<OperationValue>(&payload).ok())
            .filter(|value| value["source"].as_str().is_some_and(|s| !s.is_empty()));
        if let Some(mut value) = request {
            if let Some(object) = value.as_object_mut() {
                object.remove("output");
                object.remove("report");
            }
            let key = value.to_string();
            if key != self.operation.color_preview_pending {
                self.operation.color_frames = None;
                self.operation.color_view = false;
                self.operation.color_preview_error.clear();
                self.operation.color_preview_pending = key.clone();
            }
            if self.operation.color_preview_rx.is_none() && key != self.operation.color_preview_key {
                self.operation.color_preview_key = key;
                let (tx, rx) = mpsc::channel();
                match thread::Builder::new().spawn(move || {
                    let result = crate::engine_cli::color_preview(&value).and_then(|(graded, scopes)| {
                        Ok((color_frame_for_canvas(graded)?, color_frame_for_canvas(scopes)?))
                    });
                    let _ = tx.send(result);
                }) {
                    Ok(_) => self.operation.color_preview_rx = Some(rx),
                    Err(e) => self.operation.color_preview_error = e.to_string(),
                }
            }
        } else {
            self.operation.color_preview_pending.clear();
            self.operation.color_preview_key.clear();
            self.operation.color_preview_error.clear();
            self.operation.color_frames = None;
            self.operation.color_view = false;
        }
        if let Some(movie) = &self.operation.movie {
            self.operation.result = movie.status();
        }
        if let Some(prx) = &self.operation.progress_rx {
            while let Ok(update) = prx.try_recv() {
                self.operation.progress = Some(update);
            }
        }
        if let Some(rx) = &self.operation.receiver {
            let result = match rx.try_recv() {
                Ok(value) => Some(value),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("Operation stopped before reporting a result".into()))
                }
            };
            if let Some(result) = result {
                self.operation.running = false;
                self.operation.movie = None;
                self.operation.refreshing = false;
                self.operation.result = match result {
                    Ok(v) => {
                        if self.operation.kind == "recording_recovery_prompt" {
                            self.set_recovery_selection(&v);
                        }
                        self.operation.last_response = Some(v.clone());
                        let job = v["jobs"]
                            .as_array()
                            .and_then(|jobs| jobs.iter().find(|j| j["state"] == "completed"))
                            .unwrap_or(&v);
                        if job["state"] == "completed" || job["state"].is_null() {
                            self.operation.preview = job["studio"]["output"]
                                .as_str()
                                .or_else(|| job["output"].as_str())
                                .or_else(|| job["saved"].as_str())
                                .or_else(|| {
                                    v["files"].as_array().and_then(|files| {
                                        files
                                            .iter()
                                            .find(|f| f["recovered"] == true)
                                            .or_else(|| files.first())
                                            .and_then(|f| f["path"].as_str())
                                    })
                                })
                                .map(PathBuf::from)
                                .filter(|p| {
                                    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
                                });
                        }
                        if let Some(id) = job["id"].as_u64() {
                            self.operation.id = id.to_string();
                        }
                        if self.operation.kind == "dvd_remote" {
                            if let Some(delay) = v["repeat_delay_ms"].as_u64() {
                                self.operation.remote_repeat_ms = delay;
                            }
                            format_remote_lines(&v).join("\n")
                        } else if self.operation.kind == "layout_scaling" {
                            format_layout_scaling_lines(&v).join("\n")
                        } else if self.operation.kind == "captions" {
                            format_captions_lines(&v).join("\n")
                        } else if self.operation.kind == "streaming_outputs" {
                            format_streaming_outputs_lines(&v).join("\n")
                        } else if self.operation.kind == "transport_rist" {
                            format_transport_rist_lines(&v).join("\n")
                        } else if self.operation.kind == "stream_health" {
                            format_stream_health_lines(&v).join("\n")
                        } else if self.operation.kind == "jpeg2000" {
                            format_jpeg2000_lines(&v).join("\n")
                        } else {
                            serde_json::to_string_pretty(&v).unwrap_or_else(|_| v.to_string())
                        }
                    }
                    Err(e) => {
                        self.operation.last_response = None;
                        if matches!(
                            self.operation.kind,
                            "network_delivery" | "memory_budget" | "output_projector"
                        ) {
                            if let Ok(parsed) = serde_json::from_str::<OperationValue>(&e) {
                                if parsed.is_object() {
                                    self.operation.last_response = Some(parsed);
                                }
                            }
                        }
                        format!("Error: {e}")
                    }
                };
                self.operation.receiver = None;
                if self.operation.kind == "scene_collections" {
                    let _ = self.mcp.studio_reload_scenes();
                    let _ = self.reload_studio_settings_from_disk();
                    self.pro_collections_synced = None;
                }
                self.operation.progress_rx = None;
                if let Some(bundles) = self.operation.preview_bundle_rx.take() {
                    if let Ok(bundle) = bundles.try_recv() {
                        self.operation.picture_frame = Some(bundle.frame);
                        self.operation.picture_open = true;
                        self.operation.preview_view.set_picture(bundle.picture);
                        self.operation
                            .preview_view
                            .transport
                            .seek_frame(bundle.initial_frame);
                        self.operation.preview_view.comparison.enabled = false;
                        self.operation.preview_view.comparison.divider = bundle.split_ratio;
                        self.operation.preview_view.message.clear();
                        self.operation.preview_before = bundle.before_xrgb;
                        self.operation.preview_after = bundle.after_xrgb;
                        self.operation.preview_rendered = Some(bundle.rendered_xrgb);
                        self.operation.preview_source = bundle.source_path;
                        self.operation.preview_request = Some(bundle.request);
                        self.operation.preview_base_frames =
                            (bundle.base_frame_a, bundle.base_frame_b);
                        self.operation.preview_frame_counts =
                            (bundle.frame_count_a, bundle.frame_count_b);
                        self.operation.preview_meta = bundle.meta_line;
                    }
                } else if let Some(frames) = self.operation.picture_result.take() {
                    self.operation.picture_frame = frames.try_recv().ok();
                    self.operation.picture_open = self.operation.picture_frame.is_some();
                }
                if let Some(frames) = self.operation.menu_result.take() {
                    self.operation.menu_frame = frames.try_recv().ok();
                    if self.operation.kind == "dvd_nav" {
                        self.operation.menu_open = self.operation.menu_frame.is_some();
                    }
                    if self.operation.kind == "dvd_remote" {
                        if let (Some(ref mut session), Some(ref resp)) =
                            (self.remote_window.as_mut(), self.operation.last_response.as_ref())
                        {
                            let decoded = self.operation.menu_frame.as_ref().map(|f| {
                                crate::dvd_remote::DecodedFrame {
                                    width: f.width,
                                    height: f.height,
                                    rgba: f.rgba.clone(),
                                    frame_index: resp["playback"]["current_frame_index"]
                                        .as_u64()
                                        .unwrap_or(0),
                                    pts_ms: resp["position_ms"].as_u64().unwrap_or(0),
                                    digest: resp["playback"]["frame_digest"]
                                        .as_str()
                                        .unwrap_or_default()
                                        .to_owned(),
                                    mean_luma: resp["playback"]["mean_luma"]
                                        .as_u64()
                                        .unwrap_or(0) as u8,
                                }
                            });
                            session.sync_external(resp, decoded.as_ref());
                        }
                    }
                }
                self.operation.next_queue_poll = Instant::now() + Duration::from_secs(1);
            }
        }
        if self.operation.kind == "render_queue"
            && !self.operation.running
            && Instant::now() >= self.operation.next_queue_poll
        {
            if (self.operation.action == "list" || (matches!(self.operation.action, "watch_start" | "watch_status") && self.operation.last_response.as_ref().is_some_and(|v| v["enabled"] == true))) && self.operation.last_response.is_some() {
                let (tx, rx) = mpsc::channel();
                self.operation.receiver = Some(rx);
                self.operation.running = true;
                self.operation.refreshing = true;
                self.operation.next_queue_poll = Instant::now() + Duration::from_secs(1);
                let action = self.operation.action;
                thread::spawn(move || {
                    let _ = tx.send(crate::engine_cli::gui_operation("render_queue", if matches!(action, "watch_start" | "watch_status") { r#"{"action":"watch_status"}"# } else { r#"{"action":"list"}"# }));
                });
            }
            if !self.operation.running {
                let job = self.operation.last_response.as_ref().and_then(|v| {
                    if v["id"].as_u64().is_some() {
                        Some(v)
                    } else {
                        v["jobs"].as_array()?.first()
                    }
                });
                if let Some((id, state)) =
                    job.and_then(|v| Some((v["id"].as_u64()?, v["state"].as_str()?)))
                {
                    if matches!(state, "queued" | "running" | "waiting" | "cancelling") {
                        let (tx, rx) = mpsc::channel();
                        self.operation.receiver = Some(rx);
                        self.operation.running = true;
                        self.operation.refreshing = true;
                        self.operation.next_queue_poll = Instant::now() + Duration::from_secs(1);
                        thread::spawn(move || {
                            let input = serde_json::json!({"action":"status","id":id}).to_string();
                            let _ =
                                tx.send(crate::engine_cli::gui_operation("render_queue", &input));
                        });
                    }
                }
            }
        }
        if self.operation.running && self.operation.kind == "render_queue" {
            if let Some(rx) = &self.operation.queue_updates {
                if let Ok(response) = rx.try_recv() {
                    if let Ok(snapshot) = response {
                        self.operation.last_response = Some(snapshot);
                    }
                    self.operation.queue_updates = None;
                }
            } else if Instant::now() >= self.operation.next_queue_poll {
                let (tx, rx) = mpsc::channel();
                self.operation.queue_updates = Some(rx);
                self.operation.next_queue_poll = Instant::now() + Duration::from_millis(500);
                thread::spawn(move || {
                    let _ = tx.send(crate::render::operation(
                        &serde_json::json!({"action":"list"}),
                    ));
                });
            }
        } else {
            self.operation.queue_updates = None;
        }
        let x = 24;
        let width = w - 48;
        c.panel(x, 64, width, h - 100, 6, PANEL, LINE);
        if self.operation.color_view && self.operation.kind == "color_scopes" {
            if let Some((graded, scopes)) = &self.operation.color_frames {
                c.txt(x + 24, 107, width - 200, "Graded picture · post-grade scopes", 22, true, WHITE);
                let half = (width - 72) / 2;
                c.txt(x + 24, 150, half, "Graded frame", 14, true, SOFT);
                c.txt(x + 48 + half, 150, half, "Scopes", 14, true, SOFT);
                draw_color_frame(c, graded, x + 24, 174, half, h - 236);
                draw_color_frame(c, scopes, x + 48 + half, 174, half, h - 236);
                self.btn(c, x + width - 140, 102, 116, 38, "op:color-close", "Back", 0);
                return;
            }
        }
        if self.operation.menu_open {
            if let Some(frame) = &self.operation.menu_frame {
                draw_color_frame(c, frame, x + 24, 152, width - 48, h - 256);
                c.txt(x + 24, 107, width - 200, "DVD menu", 22, true, WHITE);
                self.btn(c, x + width - 140, 102, 116, 38, "op:menu-close", "Back", 0);
                return;
            }
        }
        if self.operation.picture_open {
            if self.operation.kind == "preview_viewport"
                && (self.operation.preview_rendered.is_some()
                    || !self.operation.preview_view.message.is_empty())
            {
                self.operation.preview_view.viewport.area =
                    crate::preview_viewport::Rect::new(x + 24, 152, width - 48, h - 256);
                let (before_slice, after_slice) = if self.operation.preview_view.comparison.enabled {
                    (
                        self.operation
                            .preview_before
                            .as_deref()
                            .or(self.operation.preview_rendered.as_deref()),
                        self.operation
                            .preview_after
                            .as_deref()
                            .or(self.operation.preview_rendered.as_deref()),
                    )
                } else {
                    (self.operation.preview_rendered.as_deref(), None)
                };
                let regions = self
                    .operation
                    .preview_view
                    .draw(c, before_slice, after_slice);
                for (control, rect) in regions {
                    let key = match control {
                        crate::preview_viewport::Control::StepBack => "pv:step_back",
                        crate::preview_viewport::Control::StepForward => "pv:step_forward",
                        crate::preview_viewport::Control::Compare => "pv:compare",
                        crate::preview_viewport::Control::Scrub => "pv:scrub",
                        crate::preview_viewport::Control::Split => "pv:split",
                    };
                    self.hit(c, rect.x, rect.y, rect.w, rect.h, key);
                }
                c.txt(x + 24, 96, width - 200, "Preview viewport", 22, true, WHITE);
                if !self.operation.preview_meta.is_empty() {
                    c.txt(x + 24, 126, width - 200, &self.operation.preview_meta, 12, false, SOFT);
                }
                self.btn(c, x + width - 140, 102, 116, 38, "op:menu-close", "Back", 0);
                return;
            }
            if let Some(frame) = &self.operation.picture_frame {
                let scale = (c.px(width - 48) as f64 / frame.width as f64)
                    .min(c.px(h - 248) as f64 / frame.height as f64);
                let dw = (frame.width as f64 * scale) as usize;
                let dh = (frame.height as f64 * scale) as usize;
                let stride = c.w as usize;
                let left = stride.saturating_sub(dw) / 2;
                let top = c.px(156).max(0) as usize;
                let pixels = c.data();
                for y in 0..dh {
                    let sy = y * frame.height / dh;
                    for x in 0..dw {
                        let src = (sy * frame.width + x * frame.width / dw) * frame.channels;
                        if let Some(pixel) = pixels.get_mut((top + y) * stride + left + x) {
                            if frame.channels >= 4 {
                                let a = u32::from(frame.pixels[src + 3]);
                                if a == 255 {
                                    *pixel = u32::from_be_bytes([
                                        0,
                                        frame.pixels[src],
                                        frame.pixels[src + 1],
                                        frame.pixels[src + 2],
                                    ]);
                                } else if a > 0 {
                                    let inv = 255 - a;
                                    let bg = *pixel;
                                    let br = (bg >> 16) & 0xff;
                                    let bg_g = (bg >> 8) & 0xff;
                                    let bb = bg & 0xff;
                                    let r = (u32::from(frame.pixels[src]) * a + br * inv + 127) / 255;
                                    let g = (u32::from(frame.pixels[src + 1]) * a + bg_g * inv + 127) / 255;
                                    let b = (u32::from(frame.pixels[src + 2]) * a + bb * inv + 127) / 255;
                                    *pixel = (r << 16) | (g << 8) | b;
                                }
                            } else {
                                let rgb = &frame.pixels[src..src + 3];
                                *pixel = u32::from_be_bytes([0, rgb[0], rgb[1], rgb[2]]);
                            }
                        }
                    }
                }
                c.txt(x + 24, 107, width - 200, "DVD menu", 22, true, WHITE);
                self.btn(c, x + width - 140, 102, 116, 38, "op:menu-close", "Back", 0);
                return;
            }
        }
        if let Some(field) = self.operation.list.clone() {
            if field == "__steps" {
                c.txt(x + 24, 106, width - 48, "Media steps", 24, true, WHITE);
                c.txt(x + 24, 142, width - 48, "Select a step, change its order, then save for future renders.", 14, false, SOFT);
                let names: Vec<_> = self.operation.steps.iter().map(|step| {
                    let name = step["operation"].as_str().unwrap_or("Media operation").replace('_', " ");
                    let parameters = step.as_object().into_iter().flat_map(|fields| fields.iter())
                        .filter(|(key, _)| key.as_str() != "operation")
                        .map(|(key, value)| format!("{}: {}", key.replace('_', " "), value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string())))
                        .collect::<Vec<_>>().join("  ·  ");
                    if parameters.is_empty() { format!("{name}  ·  Default settings") } else { format!("{name}  ·  {parameters}") }
                }).collect();
                let per_page = ((h - 330) / 44).max(1) as usize;
                let max_page = names.len().saturating_sub(1) / per_page;
                self.operation.steps_page = self.operation.steps_page.min(max_page);
                let page = self.operation.steps_page;
                for (index, name) in names.iter().enumerate().skip(page * per_page).take(per_page) {
                    self.btn(c, x + 24, 180 + (index - page * per_page) as i32 * 44, width - 48, 38,
                        &format!("op:step-select:{index}"), &format!("{}  {name}", index + 1),
                        if index == self.operation.selected_step { 2 } else { 0 });
                }
                let previous = format!("op:steps-page:{}", page.saturating_sub(1));
                let next = format!("op:steps-page:{}", page + 1);
                self.btn(c, x + width - 172, 106, 68, 34,
                    if page > 0 { &previous } else { "" }, "‹", 0);
                self.btn(c, x + width - 96, 106, 68, 34,
                    if page < max_page { &next } else { "" }, "›", 0);
                let row = h - 130;
                self.btn(c, x + 24, row, 116, 38, "op:step-up", "Move up", 0);
                self.btn(c, x + 148, row, 116, 38, "op:step-down", "Move down", 0);
                self.btn(c, x + 272, row, 116, 38, "op:step-remove", "Remove", 0);
                self.btn(c, x + 396, row, 116, 38, "op:step-save", "Save steps", 1);
                self.btn(c, x + 520, row, 116, 38, "op:steps-close", "Done", 2);
                return;
            }
            let columns = list_columns(self.operation.kind, &field);
            let count = self.operation.rows.get(&field).map_or(0, Vec::len);
            c.txt(
                x + 24,
                110,
                width - 48,
                &format!("{}   ·   {count} rows", field.replace('_', " ")),
                24,
                true,
                WHITE,
            );
            let col = (width - 64) / 3;
            let per_page = ((h - 390) / 76).max(1) as usize * 3;
            let max_page = columns.len().saturating_sub(1) / per_page;
            self.operation.list_page = self.operation.list_page.min(max_page);
            let page = self.operation.list_page;
            let previous = format!("op:list-page:{}", page.saturating_sub(1));
            let next = format!("op:list-page:{}", page + 1);
            self.btn(c, x + width - 172, 106, 68, 34, if page > 0 { &previous } else { "" }, "‹", 0);
            self.btn(c, x + width - 96, 106, 68, 34, if page < max_page { &next } else { "" }, "›", 0);
            for (i, (name, kind)) in columns.iter().skip(page * per_page).take(per_page).enumerate() {
                let left = x + 24 + (i % 3) as i32 * (col + 8);
                let top = 170 + (i / 3) as i32 * 76;
                let key = format!("cell.{name}");
                let value = self.operation.field(&key).to_owned();
                let label = match (self.operation.kind, *name) {
                    ("photo_slideshow", "path") => "Photo".into(),
                    ("photo_slideshow", "duration_ms") => "Time in milliseconds (optional)".into(),
                    ("time_remap", "bezier_first") => "Bezier first speed".into(),
                    ("time_remap", "bezier_second") => "Bezier second speed".into(),
                    _ => name.replace('_', " "),
                };
                c.txt(left, top, col, &label, 14, true, SOFT);
                if let Some(opts) = kind.strip_prefix("choice:") {
                    let choices: Vec<&str> = opts.split(',').collect();
                    let shown = if value.is_empty() {
                        choices.first().copied().unwrap_or("Choose")
                    } else {
                        &value
                    };
                    self.btn(
                        c,
                        left,
                        top + 22,
                        col,
                        36,
                        &format!("op:cell-choice:{name}"),
                        &format!("{shown}   ›"),
                        0,
                    );
                    continue;
                }
                let toggle = *kind == "bool";
                let path = *kind == "path";
                let label = if value.is_empty() {
                    if toggle {
                        "false"
                    } else {
                        "Click to enter"
                    }
                } else {
                    &value
                };
                let action = if toggle { "column" } else { "cell" };
                let cell_w = col - if path { 80 } else { 0 };
                let cell_active = !toggle && self.operation.dynamic_editing == key;
                self.btn(
                    c,
                    left,
                    top + 22,
                    cell_w,
                    36,
                    &format!("op:{action}:{name}"),
                    label,
                    if self.operation.dynamic_editing == key {
                        2
                    } else {
                        0
                    },
                );
                if cell_active {
                    self.record_text_caret(
                        c,
                        left,
                        top + 22,
                        cell_w,
                        36,
                        left + 4,
                        top + 22,
                        (cell_w - 8).max(20),
                        36,
                        &value,
                        13,
                        true,
                        true,
                    );
                }
                if path {
                    self.btn(
                        c,
                        left + col - 74,
                        top + 22,
                        74,
                        36,
                        &format!("op:file:{name}"),
                        "Browse",
                        0,
                    );
                }
            }
            let y = 184 + columns.len().saturating_sub(page * per_page).min(per_page).div_ceil(3) as i32 * 76;
            self.btn(c, x + 24, y, 152, 38, "op:row", "Add row", 1);
            self.btn(c, x + 184, y, 152, 38, "op:row-undo", "Undo last row", 0);
            self.btn(c, x + 344, y, 152, 38, "op:row-close", "Done", 2);
            if let Some(rows) = self.operation.rows.get(&field) {
                for (i, row) in rows
                    .iter()
                    .enumerate()
                    .rev()
                    .take(((h - y - 134) / 26).max(0) as usize)
                    .enumerate()
                {
                    let line = row
                        .1
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(key, value)| {
                            format!(
                                "{}  {}",
                                key.replace('_', " "),
                                value
                                    .as_str()
                                    .map(str::to_owned)
                                    .unwrap_or_else(|| value.to_string())
                            )
                        })
                        .collect::<Vec<_>>()
                        .join("    ");
                    c.txt(
                        x + 24,
                        y + 60 + i as i32 * 26,
                        width - 48,
                        &format!("{}   {line}", row.0 + 1),
                        14,
                        false,
                        SOFT,
                    );
                }
            }
            return;
        }
        c.txt(
            x + 24,
            106,
            width - 48,
            crate::studio_viewport::operations_page()["title"]
                .as_str()
                .unwrap_or("Operations"),
            24,
            true,
            WHITE,
        );
        // The declaration carries what the chosen operation does, so the panel
        // says it rather than repeating the chooser's own instruction.
        let hint = match (self.operation.kind, self.operation.action) {
            ("autopilot", "status") => "Review active plans, pending proposals, verified outputs, and compute topology.",
            ("autopilot", "propose") => "Measure a source and stage a reviewable proposal without writing to the library.",
            ("autopilot", "accept") => "Accept or edit a pending proposal to authorize deterministic execution.",
            ("autopilot", "execute") => "Convert and verify media through the multicore and hardware-accelerated pipeline.",
            ("autopilot", "plan") => "Save a measured recipe. Leave fields blank for automatic choices. Peer suggestions require review.",
            ("autopilot", "undo") => "Restore the previous plan. Completed exports stay in place.",
            ("preview_viewport", "compare") => "Choose two videos or pictures (MP4, MKV, MPEG-2, PNG, PAM, PPM, BMP). Set compare align to match different sizes.",
            ("preview_viewport", "transform") => "Choose a video or picture (MP4, MKV, MPEG-2, PNG, PAM, PPM, BMP). Leave output blank for interactive preview.",
            ("preview_viewport", "guides") => "Choose a video or picture, or enter width and height to calculate broadcast safe-area guides.",
            ("preview_viewport", "scopes") => "Choose a video or picture to measure 16-bit RGB parade, luma waveform, vectorscope and histogram.",
            ("preview_viewport", _) => "Choose a video or picture, or enter width and height to inspect framing, colour and timing metadata.",
            ("per_app_audio", "start") => "Enter one target or pick from Sessions. Use Fields for audio quality, duration and speaker mute.",
            ("per_app_audio", "status") => "Enter a recording label or leave it blank to show all tracks.",
            ("per_app_audio", "stop") => "Enter one recording label. Leaving the label blank stops every recording.",
            ("per_app_audio", "list_sessions") => "Run the operation to find applications playing audio. Selecting a session prepares a recording.",
            ("photo_slideshow", _) => "Choose a folder or add photos in order. Fill crops the edges. Fit keeps the whole photo.",
            _ => operation_widget()["controls"][self.operation.kind]["description"]
                .as_str()
                .unwrap_or("Choose an operation. Run it now or add a step for the next render or recording."),
        };
        c.txt(x + 24, 140, width - 48, hint, 14, false, SOFT);
        let operations = operation_names();
        let page = self.operation.choices_page;
        let previous_page = format!("op:page:{}", page.saturating_sub(1));
        let next_page = format!("op:page:{}", page + 1);
        for (i, kind) in operations.iter().skip(page * 4).take(4).enumerate() {
            let label = operation_widget()["controls"][*kind]["label"]
                .as_str()
                .unwrap_or(kind);
            self.btn(
                c,
                x + 24 + i as i32 * ((width - 56) / 4 + 8),
                169,
                (width - 56) / 4,
                37,
                &format!("op:kind:{kind}"),
                label,
                if self.operation.kind == *kind { 2 } else { 0 },
            );
        }
        self.btn(
            c,
            x + width - 120,
            106,
            42,
            34,
            if page > 0 { &previous_page } else { "" },
            "‹",
            0,
        );
        self.btn(
            c,
            x + width - 70,
            106,
            42,
            34,
            if (page + 1) * 4 < operations.len() {
                &next_page
            } else {
                ""
            },
            "›",
            0,
        );
        let actions = widget_list(self.operation.kind, "actions");
        let compact_actions = actions.len() > 9;
        let (action_cols, action_btn_w, action_btn_h, action_col_step, action_row_step) =
            if self.operation.kind == "dvd_nav" {
                let cols = 4usize;
                let gap = 8;
                let usable = (width - 48).max(560);
                let bw = (usable - (cols as i32 - 1) * gap) / cols as i32;
                (cols, bw, 38, bw + gap, 46)
            } else if compact_actions {
                let usable = (width - 48).max(560);
                let cols = ((usable + 6) / 110).clamp(5, 10) as usize;
                let gap = 6;
                let bw = (usable - (cols as i32 - 1) * gap) / cols as i32;
                (cols, bw, 30, bw + gap, 36)
            } else if (self.operation.kind == "dvd_remote"
                || self.operation.kind == "transport_rist")
                && actions.len() > 5
            {
                let usable = (width - 48).max(560);
                let cols = actions.len().min(8);
                let gap = 6;
                let bw = ((usable - (cols as i32 - 1) * gap) / cols as i32).min(102);
                (cols, bw, 36, bw + gap, 44)
            } else {
                (5usize, 105, 36, 112, 44)
            };
        for (i, a) in actions.iter().enumerate() {
            let label = match (self.operation.kind, *a) {
                ("autopilot", "status") => "Status",
                ("autopilot", "propose") => "Propose",
                ("autopilot", "accept") => "Accept",
                ("autopilot", "execute") => "Execute",
                ("autopilot", "plan") => "Plan",
                ("autopilot", "undo") => "Undo",
                ("preview_viewport", "inspect") => "Inspect",
                ("preview_viewport", "transform") => "Transform",
                ("preview_viewport", "compare") => "Compare",
                ("preview_viewport", "guides") => "Guides",
                ("preview_viewport", "scopes") => "Scopes",
                ("per_app_audio", "list_sessions") => "Sessions",
                ("per_app_audio", "start") => "Start",
                ("per_app_audio", "stop") => "Stop",
                ("dvd_nav", "play") => "Play DVD",
                ("dvd_nav", "next_chapter") => "Next chapter",
                ("dvd_nav", "previous_chapter") => "Previous chapter",
                ("dvd_nav", "next_angle") => "Next angle",
                ("dvd_nav", "previous_angle") => "Previous angle",
                ("dvd_nav", "next_audio") => "Next audio",
                ("dvd_nav", "previous_audio") => "Previous audio",
                ("dvd_nav", "next_subtitle") => "Next subtitle",
                ("dvd_nav", "previous_subtitle") => "Previous subtitle",
                ("dvd_nav", "subtitles_off") => "Subtitles off",
                ("dvd_nav", "advance") => "Advance time",
                ("dvd_nav", "open_menu") => "Open menu",
                ("dvd_nav", "menu_picture") => "DVD menu",
                ("dvd_nav", "subpicture_png") => "Subtitle image",
                ("output_projector", "targets") => "Targets",
                ("dvd_remote", "inspect") => "Inspect",
                ("dvd_remote", "press") => "Press",
                ("dvd_remote", "jump") => "Jump",
                ("dvd_remote", "keymap") => "Keymap",
                ("dvd_remote", "frame") => "Frame",
                ("dvd_remote", "window") => "Window",
                ("dvd_remote", "unload") => "Unload",
                ("output_projector", "open") => "Open",
                ("output_projector", "render_frame") => "Render frame",
                ("output_projector", "configure") => "Configure",
                ("output_projector", "close") => "Close",
                ("output_projector", "close_all") => "Close all",
                ("output_projector", "status") => "Status",
                (_, "watch_start") => "Start watch",
                (_, "watch_status") => "Watch status",
                (_, "watch_stop") => "Stop watch",
                (_, "play") => "Play DVD",
                (_, "menu_picture") => "DVD menu",
                (_, "pause") => "Pause",
                (_, "resume") => "Resume",
                (_, "toggle") => "Toggle",
                (_, "status") => "Status",
                ("color_scopes", "measure") => "Measure",
                ("color_scopes", "grade") => "Grade",
                ("color_scopes", "export_lut") => "Export LUT",
                ("clip_color_match", "analyze") => "Analyse",
                ("clip_color_match", "preview") => "Preview",
                ("clip_color_match", "match") => "Match",
                ("clip_color_match", "export_lut") => "Export LUT",
                ("captions", "report") => "Report",
                ("legacy_intake", "probe") => "Probe",
                ("legacy_intake", "inspect") => "Inspect",
                ("legacy_intake", "demux") => "Demux",
                ("legacy_intake", "convert") => "Convert",
                ("legacy_intake", "remux") => "Remux",
                ("radio_podcast", "catalog_search") => "Search radio",
                ("radio_podcast", "catalog_genres") => "Genres",
                ("radio_podcast", "catalog_add") => "Add station",
                ("radio_podcast", "catalog_remove") => "Remove stn",
                ("radio_podcast", "catalog_import") => "Import list",
                ("radio_podcast", "catalog_probe") => "Probe stn",
                ("radio_podcast", "capture_station") => "Capture radio",
                ("radio_podcast", "capture_parallel") => "Multi-station",
                ("radio_podcast", "wishlist_add") => "Add wish",
                ("radio_podcast", "wishlist_list") => "Wishlist",
                ("radio_podcast", "wishlist_remove") => "Remove wish",
                ("radio_podcast", "podcast_probe") => "Probe feed",
                ("radio_podcast", "podcast_download") => "Download ep",
                ("radio_podcast", "schedule_add") => "Add sched",
                ("radio_podcast", "schedule_list") => "Schedules",
                ("radio_podcast", "schedule_remove") => "Remove sched",
                ("radio_podcast", "schedule_run") => "Run now",
                ("radio_podcast", "scheduler_start") => "Start auto",
                ("radio_podcast", "scheduler_stop") => "Stop auto",
                ("radio_podcast", "scheduler_status") => "Auto status",
                ("captions", "convert") => "Convert",
                ("captions", "conform") => "Conform",
                ("captions", "shift") => "Shift",
                ("captions", "fix_overlaps") => "Fix overlaps",
                ("captions", "layout") => "Layout",
                ("captions", "decode_cea") => "Decode CEA",
                ("recording_recovery_prompt", "list") => "List",
                ("recording_recovery_prompt", "recover") => "Recover",
                ("recording_recovery_prompt", "keep_partial") => "Keep partial",
                ("recording_recovery_prompt", "discard") => "Discard",
                ("recording_recovery_prompt", "restore") => "Restore",
                ("radio_recorder", "stations_list") => "Stations",
                ("radio_recorder", "station_add") => "Add station",
                ("radio_recorder", "station_remove") => "Remove",
                ("radio_recorder", "record_station") => "Record",
                ("radio_recorder", "record_multi") => "Record group",
                ("radio_recorder", "schedule_list") => "Schedules",
                ("radio_recorder", "schedule_add") => "Add sched",
                ("radio_recorder", "schedule_remove") => "Del sched",
                ("radio_recorder", "schedule_run_due") => "Run due",
                ("radio_recorder", "wishlist_list") => "Wishlist",
                ("radio_recorder", "wishlist_add") => "Add wish",
                ("radio_recorder", "wishlist_remove") => "Remove wish",
                ("radio_recorder", "history") => "History",
                ("podcast_manager", "list_subscriptions") => "Feeds",
                ("podcast_manager", "subscribe") => "Subscribe",
                ("podcast_manager", "unsubscribe") => "Unsub",
                ("podcast_manager", "refresh") => "Refresh",
                ("podcast_manager", "episodes") => "Episodes",
                ("podcast_manager", "download_episode") => "Download",
                ("podcast_manager", "schedule_set") => "Schedule",
                ("podcast_manager", "schedule_run_due") => "Run due",
                ("timecode_slate", "burn") => "Burn in",
                ("timecode_slate", "slate") => "Slate card",
                ("timecode_slate", "guides") => "Safe areas",
                ("render_delay", "set") => "Set delay",
                ("render_delay", "clear") => "Clear delay",
                ("render_delay", "list") => "List sources",
                ("restore_presets", "list") => "List",
                ("restore_presets", "show") => "Show",
                ("restore_presets", "plan") => "Plan",
                ("restore_presets", "apply") => "Apply",
                ("restore_presets", "save") => "Save",
                ("restore_presets", "duplicate") => "Duplicate",
                ("restore_presets", "delete") => "Delete",
                ("restore_presets", "import") => "Import",
                ("restore_presets", "export") => "Export",
                ("restore_presets", "preview") => "Preview",
                ("scene_collections", "list") => "List",
                ("scene_collections", "create") => "New col",
                ("scene_collections", "show") => "Show",
                ("scene_collections", "export") => "Export",
                ("scene_collections", "import") => "Import",
                ("scene_collections", "duplicate") => "Duplicate",
                ("scene_collections", "rename") => "Rename",
                ("scene_collections", "delete") => "Delete",
                ("scene_collections", "switch") => "Switch",
                ("scene_collections", "detect_missing") => "Missing",
                ("scene_collections", "relink") => "Relink",
                ("scene_collections", "profiles_list") => "Profiles",
                ("scene_collections", "profiles_create") => "New prof",
                ("scene_collections", "profiles_duplicate") => "Dup prof",
                ("scene_collections", "profiles_rename") => "Ren prof",
                ("scene_collections", "profiles_delete") => "Del prof",
                ("scene_collections", "profiles_export") => "Exp prof",
                ("scene_collections", "profiles_import") => "Imp prof",
                ("scene_collections", "profiles_apply") => "Apply prof",
                ("disc_mastering", "master_iso") => "ISO / UDF",
                ("disc_mastering", "append_session") => "Add session",
                ("disc_mastering", "author_dvd") => "DVD-Video",
                ("disc_mastering", "author_bdmv") => "Blu-ray",
                ("disc_mastering", "author_cdda") => "Audio CD",
                ("disc_mastering", "author_mp3_cd") => "MP3 CD",
                ("disc_mastering", "verify") => "Verify",
                ("disc_mastering", "list_burners") => "Burners",
                ("disc_mastering", "burn_disc") => "Burn disc",
                ("disc_mastering", "burn_audio_cd") => "Burn Audio CD",
                ("jpeg2000", "probe") => "Probe",
                ("jpeg2000", "encode_image") => "Encode img",
                ("jpeg2000", "decode_image") => "Decode img",
                ("jpeg2000", "encode_video") => "Encode vid",
                ("jpeg2000", "decode_video") => "Decode vid",
                ("jpeg2000", "transcode") => "Transcode",
                ("jpeg2000", "verify") => "Verify",
                _ => *a,
            };
            self.btn(
                c,
                x + 24 + (i % action_cols) as i32 * action_col_step,
                216 + (i / action_cols) as i32 * action_row_step,
                action_btn_w,
                action_btn_h,
                &format!("op:action:{a}"),
                label,
                if self.operation.action == *a { 2 } else { 0 },
            );
        }
        if self.operation.kind == "transport_srt" || self.operation.kind == "transport_rist" {
            for (i, role) in widget_list(self.operation.kind, "roles").iter().enumerate() {
                self.btn(
                    c,
                    x + 24 + i as i32 * 145,
                    262,
                    138,
                    36,
                    &format!("op:role:{role}"),
                    role,
                    if self.operation.role == *role { 2 } else { 0 },
                );
            }
        }
        let selection = self.operation.last_response.as_ref()
            .filter(|_| self.operation.kind == "recording_recovery_prompt")
            .and_then(|r| r["recordings"].as_array())
            .and_then(|rows| {
                let path = self.operation.field("path");
                let index = rows.iter().position(|row| row["path"] == path)?;
                let name = std::path::Path::new(path).file_name()?.to_string_lossy().into_owned();
                Some((index, rows.len(), name))
            });
        let action_rows = actions.len().div_ceil(action_cols) as i32;
        if self.operation.kind == "time_remap" {
            c.txt(x + 24, 233, width - 48,
                "A ratio of 0.5 halves the duration. A ratio of 2 doubles it. Speed points override the constant ratio.",
                14, false, SOFT);
        }
        let top = if self.operation.kind == "transport_srt" || self.operation.kind == "transport_rist" {
            316
        } else if let Some((index, total, name)) = selection {
            let previous = format!("op:recording:{}", index.saturating_sub(1));
            let next = format!("op:recording:{}", index + 1);
            self.btn(c, x + 24, 264, 40, 32, if index > 0 { &previous } else { "" }, "‹", 0);
            self.btn(c, x + 72, 264, 40, 32, if index + 1 < total { &next } else { "" }, "›", 0);
            c.txt(x + 124, 270, width - 148,
                &format!("Selected {} of {total}   ·   {name}", index + 1), 14, true, WHITE);
            308
        } else if action_rows > 1 {
            216 + action_rows * action_row_step + if compact_actions { 8 } else { 12 }
        } else {
            274
        };
        let col = (width - 64) / 3;
        if self.operation.kind == "photo_slideshow" {
            let hint = match (self.operation.field("controls"), self.operation.field_page) {
                ("auto", _) => "Choose where to save your movie. Short soundtracks repeat to the end.",
                (_, 0) => "Each photo includes its transition. Set individual times in the photo list.",
                (_, 1) => "Manual motion uses percentages. Set both dimensions to zero for Auto.",
                _ => "Auto chooses H.264 for MP4 and 10-bit ProRes for MOV. Fades use milliseconds.",
            };
            c.txt(x + 24, 237, width - 232, hint, 14, false, SOFT);
        }
        let mut fields = self.operation.visible_fields();
        if self.operation.kind == "render_queue" {
            fields.retain(|spec| {
                let key = spec.split(':').next().unwrap_or_default();
                match self.operation.action {
                    "status" | "cancel" => key == "id",
                    "watch_status" | "watch_stop" => false,
                    "list" => false,
                    "run" => key == "workers",
                    "watch_start" => matches!(
                        key,
                        "directory"
                            | "presets"
                            | "preset"
                            | "priority"
                            | "settle_ms"
                            | "ignore_suffixes"
                            | "bitrate_kbps"
                            | "height"
                            | "workers"
                            | "poll_ms"
                            | "retries"
                    ),
                    _ => !matches!(
                        key,
                        "directory"
                            | "presets"
                            | "preset"
                            | "priority"
                            | "settle_ms"
                            | "ignore_suffixes"
                            | "id"
                    ),
                }
            });
        }
        let start = self.operation.field_page * 9;
        let visible = fields.len().saturating_sub(start).min(9);
        for (i, spec) in fields.iter().skip(start).take(visible).enumerate() {
            let parts: Vec<_> = spec.split(':').collect();
            let key = parts[0];
            let kind = parts.get(1).copied().unwrap_or("text");
            let fx = x + 24 + (i % 3) as i32 * (col + 8);
            let fy = top + (i / 3) as i32 * 70;
            if kind == "list" {
                let rows = self.operation.rows.get(key).map_or(0, Vec::len);
                let label = if self.operation.kind == "time_remap" {
                    match key {
                        "speed_points" => "Speed points",
                        "segments" => "Timeline segments",
                        _ => key,
                    }
                    .to_owned()
                } else if self.operation.kind == "photo_slideshow" {
                    "Photos in order".into()
                } else if self.operation.kind == "clip_color_match" {
                    "Target clips or pictures".into()
                } else {
                    key.replace('_', " ")
                };
                c.txt(fx, fy, col, &label, 14, true, SOFT);
                self.btn(
                    c,
                    fx,
                    fy + 22,
                    col,
                    35,
                    &format!("op:list:{key}"),
                    &format!("Edit list   ·   {rows} rows"),
                    0,
                );
            } else if self.operation.kind == "autopilot" && kind == "bool" {
                let label = match key {
                    "peer_access" => "Peer access for this plan",
                    "constant_frame_rate" => "Constant frame rate",
                    "execute" => "Export after filing",
                    _ => key,
                };
                let state = match (key, self.operation.field(key)) {
                    ("constant_frame_rate", "") => "Use plan",
                    _ if self.operation.effective_bool(key) => "On",
                    _ => "Off",
                };
                c.txt(fx, fy, col, label, 14, true, SOFT);
                self.btn(
                    c, fx, fy + 22, col, 35, &format!("op:toggle:{key}"),
                    state, if state == "On" { 2 } else { 0 },
                );
            } else if kind == "bool" {
                let enabled = self.operation.effective_bool(key);
                let label = if self.operation.kind == "video_stabilizer" && key == "rolling_shutter" {
                    format!("Rolling shutter   ·   {}", if enabled { "On" } else { "Off" })
                } else {
                    format!(
                        "{}: {}{}",
                        key.replace('_', " "),
                        enabled,
                        if self.operation.configured_bools.contains(key) { " (saved)" } else { "" }
                    )
                };
                self.btn(
                    c,
                    fx,
                    fy + 22,
                    col,
                    35,
                    &format!("op:toggle:{key}"),
                    &label,
                    if enabled { 2 } else { 0 },
                );
            } else if kind == "choice" {
                let label = if self.operation.kind == "time_remap" {
                    match key {
                        "interpolation" => "Interpolation",
                        "direction" => "Playback direction",
                        "ramp_shape" => "Ramp curve",
                        "audio_mode" => "Audio stretch",
                        "audio_resync" => "Audio resync",
                        "container" => "Container",
                        "video_codec" => "Video codec",
                        "audio_codec" => "Audio codec",
                        "rate_control" => "Rate control",
                        "bit_depth" => "Bit depth",
                        "chroma" => "Chroma sampling",
                        "accelerator" => "Compute route",
                        _ => key,
                    }
                    .to_owned()
                } else {
                    match (self.operation.kind, key) {
                        ("clip_color_match", "alpha") => "Alpha".into(),
                        ("clip_color_match", "output_depth") => "Output depth (bits)".into(),
                        ("clip_color_match", "consistency") => "Consistency".into(),
                        ("preview_viewport", "fit") => "Framing".to_owned(),
                        ("preview_viewport", "compare_mode") => "Comparison".to_owned(),
                        ("preview_viewport", "compare_align") => "Dimension align".to_owned(),
                        ("preview_viewport", "resampler") => "Resampler".to_owned(),
                        ("preview_viewport", "tone_map") => "HDR tone map".to_owned(),
                        ("preview_viewport", "target_color_space") => "Target colour".to_owned(),
                        ("preview_viewport", "output_bit_depth") => "Output depth".to_owned(),
                        ("preview_viewport", "accelerator") => "Accelerator".to_owned(),
                        ("per_app_audio", "match_priority") => "Window match priority".to_owned(),
                        ("per_app_audio", "mode") => "Audio to record".to_owned(),
                        ("photo_slideshow", "fit") => "Framing".into(),
                        ("photo_slideshow", "controls") => "Controls".into(),
                        ("photo_slideshow", "transition") => "Transition".into(),
                        ("photo_slideshow", "motion") => "Motion".into(),
                        ("photo_slideshow", "codec") => "Video codec".into(),
                        ("photo_slideshow", "container") => "Container".into(),
                        ("video_stabilizer", "border") => "Border".into(),
                        ("video_stabilizer", "estimator") => "Motion estimator".into(),
                        _ => key.replace('_', " "),
                    }
                };
                c.txt(fx, fy, col, &label, 14, true, SOFT);
                let mut choices: Vec<_> = parts.get(2).copied().unwrap_or("").split('|').collect();
                if self.operation.kind == "per_app_audio" && key == "mode" {
                    let mode = self.operation.field(key);
                    self.seg_row(c, fx, fy + 22, col, 35, &[
                        ("op:choice:mode:single_pid", "PID only", mode == "single_pid"),
                        ("op:choice:mode:include_tree", "Tree", mode == "include_tree"),
                        ("op:choice:mode:exclude_from_system_mix", "Mix − tree", mode == "exclude_from_system_mix"),
                    ]);
                    continue;
                }
                if self.operation.kind == "per_app_audio" && key == "audio_source" {
                    // System loopback belongs to the general capture workflow.
                    self.seg_row(c, fx, fy + 22, col, 35, &[
                        ("op:choice:audio_source:per_application", "Application", self.operation.field(key) == "per_application"),
                        ("", "System", false),
                    ]);
                    continue;
                }
                if key == "output_format" {
                    // The format cycle presents the codec layer's canonical
                    // order; identifiers the cycle does not name keep their
                    // relative position at the end.
                    choices.sort_by_key(|choice| {
                        crate::audio_track_splitter::audio_codecs::FORMAT_CYCLE
                            .iter()
                            .position(|format| *format == *choice)
                            .unwrap_or(usize::MAX)
                    });
                }
                let compact_segmented =
                    self.operation.kind == "spherical_video"
                    || (self.operation.kind == "streaming_outputs" && key == "protocol")
                    || (self.operation.kind == "preview_viewport" && key == "fit");
                if choices.len() > 3 && !compact_segmented {
                    let current = self.operation.field(key);
                    let next = choices
                        .iter()
                        .position(|&option| option == current)
                        .map_or(0, |i| (i + 1) % choices.len());
                    let label = if self.operation.kind == "per_app_audio" && key == "channel_layout" {
                        match current {
                            "" | "source" => "Preserve source".to_owned(),
                            "mono" => "Mono (1.0)".to_owned(),
                            "stereo" => "Stereo (2.0)".to_owned(),
                            "surround_2_1" => "2.1".to_owned(),
                            "surround_3_0" => "3.0".to_owned(),
                            "surround_4_0" => "4.0 (Quad)".to_owned(),
                            "surround_5_0" => "5.0".to_owned(),
                            "surround_5_1" => "5.1 Surround".to_owned(),
                            "surround_7_1" => "7.1 Surround".to_owned(),
                            other => other.replace('_', " "),
                        }
                    } else if current.is_empty() {
                        "Choose".to_owned()
                    } else {
                        current.replace('_', " ")
                    };
                    self.btn(
                        c,
                        fx,
                        fy + 22,
                        col,
                        35,
                        &format!("op:choice:{key}:{}", choices[next]),
                        &format!("{label}   ›"),
                        0,
                    );
                    continue;
                }
                if self.operation.kind == "memory_budget" && key == "mode" {
                    let current = self.operation.field(key);
                    let active = if current.is_empty() {
                        crate::memory_budget::shared_config().mode.key()
                    } else {
                        current
                    };
                    self.seg_row(
                        c,
                        fx,
                        fy + 22,
                        col,
                        35,
                        &[
                            ("op:choice:mode:standard", "Standard", active == "standard"),
                            (
                                "op:choice:mode:performance",
                                "Performance",
                                active == "performance",
                            ),
                            ("op:choice:mode:yolo", "YOLO", active == "yolo"),
                        ],
                    );
                    continue;
                }
                for (n, choice) in choices.iter().enumerate() {
                    let choice_label = if self.operation.kind == "spherical_video" {
                        match *choice {
                            "auto" => "Auto", "equirectangular" => "360°", "half_equirectangular" => "180°",
                            "cubemap" => "Cube", "mesh" => "Mesh", "monoscopic" => "Mono",
                            "top_bottom" => "Top / bottom", "side_by_side" => "Side by side",
                            "smooth" => "Smooth", "bezier" => "Bezier", "hold" => "Hold", "linear" => "Linear",
                            other => other,
                        }
                    } else if self.operation.kind == "video_stabilizer" {
                        match *choice {
                            "crop" => "Crop",
                            "zoom" => "Zoom",
                            "mirror" => "Mirror",
                            "phase" => "Phase",
                            "block" => "Block",
                            "both" => "Both",
                            other => other,
                        }
                    } else if self.operation.kind == "preview_viewport" {
                        match *choice {
                            "fit" => "Fit",
                            "fill" => "Fill",
                            "actual" => "1:1",
                            "aspect" => "Width",
                            "split" => "Split",
                            "wipe" => "Wipe",
                            other => other,
                        }
                    } else if self.operation.kind == "per_app_audio" {
                        match *choice {
                            "class" => "Class",
                            "executable" => "App",
                            "title" => "Title only",
                            "wav" => "WAV",
                            "flac" => "FLAC",
                            "aac" => "AAC",
                            other => other,
                        }
                    } else if self.operation.kind == "photo_slideshow" {
                        match *choice {
                            "auto" => "Auto", "professional" => "Professional",
                            "fit" => "Fit", "fill" => "Fill", "still" => "Still",
                            "gentle" => "Gentle", "manual" => "Manual",
                            "prores" => "ProRes", "h264" => "H.264",
                            "mp4" => "MP4", "mov" => "MOV", other => other,
                        }
                    } else if self.operation.kind == "scene_collections"
                        && matches!(key, "format" | "export_format")
                    {
                        match *choice {
                            "studio_json" => "Studio JSON",
                            "interchange_json" => "Interchange JSON",
                            other => other,
                        }
                    } else {
                        *choice
                    };
                    self.btn(
                        c,
                        fx + n as i32 * (col / choices.len() as i32),
                        fy + 22,
                        col / choices.len() as i32 - 4,
                        35,
                        &format!("op:choice:{key}:{choice}"),
                        choice_label,
                        if self.operation.field(key) == *choice
                            || (self.operation.kind == "spherical_video"
                                && self.operation.field(key).is_empty()
                                && self.operation.remap_defaults[key].as_str().unwrap_or(choices[0]) == *choice)
                            || (self.operation.kind == "clip_color_match"
                                && self.operation.field(key).is_empty()
                                && match &self.operation.clip_defaults[key] {
                                    OperationValue::String(s) => s == *choice,
                                    OperationValue::Number(n) => n.to_string() == *choice,
                                    _ => false,
                                })
                            || (matches!(self.operation.kind, "time_remap" | "video_stabilizer")
                                && self.operation.field(key).is_empty()
                                && self.operation.remap_defaults[key] == *choice)
                        {
                            2
                        } else {
                            0
                        },
                    );
                }
            } else {
                let label = if self.operation.kind == "autopilot" && key == "source" {
                    "Source file".to_owned()
                } else if self.operation.kind == "preview_viewport" {
                    match key {
                        "source" => "Source media or image",
                        "source_a" => "Before media or image",
                        "source_b" => "After media or image",
                        "output" => "Output (.png, .pam, .ppm, .bmp)",
                        "width" => "Width (px)",
                        "height" => "Height (px)",
                        "frame" => "Frame index",
                        "time_ms" => "Time (ms)",
                        "timecode" => "Timecode (HH:MM:SS:FF)",
                        "frame_a" => "Before frame index",
                        "frame_b" => "After frame index",
                        "time_a_ms" => "Before time (ms)",
                        "time_b_ms" => "After time (ms)",
                        "pan_x" => "Horizontal pan (px)",
                        "pan_y" => "Vertical pan (px)",
                        "zoom" => "Zoom (%)",
                        "zoom_steps" => "Zoom steps",
                        "split_ratio" => "Split position (0–1)",
                        "display_peak_nits" => "Display peak (nits)",
                        _ => key,
                    }.replace('_', " ")
                } else if self.operation.kind == "per_app_audio" {
                    match key {
                        "pid" => "Process ID (PID)".to_owned(),
                        "window" => "Window (title:class:executable)".to_owned(),
                        "executable" => "Executable name".to_owned(),
                        "label" => "Recording label".to_owned(),
                        "output" => "Output file".to_owned(),
                        "sample_rate" => "Sample rate Hz (blank = source)".to_owned(),
                        "channels" => "Channels 1–64 (blank = layout/source)".to_owned(),
                        "channel_map" => "Channel map (e.g. FL,FR,FC,LFE,SL,SR)".to_owned(),
                        "bitrate_kbps" => format!("AAC kbps (16–4608, default {})", self.operation.field("default_bitrate")),
                        "duration_ms" => "Duration in ms (blank for manual stop)".to_owned(),
                        _ => key.replace('_', " "),
                    }
                } else if self.operation.kind == "video_stabilizer" {
                    let label = match key {
                        "source" => "Source",
                        "output" => "Output",
                        "smoothing_window" => "Smoothing window (frames)",
                        "strength" => "Strength (0–1)",
                        "max_shift" => "Maximum shift (px)",
                        "readout_ms" => "Sensor readout (ms)",
                        "block_size" => "Block size (px)",
                        "search_range" => "Search range (px)",
                        "estimator_scale" => "Estimator downsampling factor",
                        "workers" => "Workers",
                        "bitrate_kbps" => "Video bitrate (kbps)",
                        "audio_bitrate_kbps" => "Audio bitrate (kbps)",
                        _ => key,
                    };
                    // Keep the filename visible even when a long directory
                    // fills the editable path control.
                    let path = std::path::Path::new(self.operation.field(key));
                    match path.file_name().and_then(|s| s.to_str()) {
                        Some(name) if matches!(key, "source" | "output") && path.components().count() > 1 => {
                            format!("{label}   ·   {name}")
                        }
                        _ => label.to_owned(),
                    }
                } else if self.operation.kind == "time_remap" {
                    match key {
                        "source" => "Source",
                        "output" => "Output",
                        "speed" => "Duration ratio",
                        "refinements" => "Motion refinements",
                        "bitrate_kbps" => "Target bitrate (kbps)",
                        "max_bitrate_kbps" => "Max bitrate (kbps)",
                        "search_radius" => "Search radius (px)",
                        "window_radius" => "Window radius (px)",
                        "audio_sync_offset_ms" => "Audio sync offset (ms)",
                        "audio_sync_max_offset_ms" => "Max sync offset (ms, 0=uncapped)",
                        "audio_resync_horizon_ms" => "Resync search horizon (ms)",
                        "sync_reference" => "Sync reference",
                        "target_fps" => "Target frame rate",
                        "qp" => "Quantizer (QP)",
                        "crf" => "Quality factor (CRF)",
                        "passes" => "VBR passes (1 or 2)",
                        "keyframe_interval" => "Keyframe interval",
                        "audio_bitrate_kbps" => "Audio bitrate (kbps)",
                        "audio_bit_depth" => "Audio bit depth (16/24)",
                        _ => key,
                    }.to_owned()
                } else if self.operation.kind == "dvd_remote" {
                    match key {
                        "button" if self.operation.action == "press" => "Button or alias",
                        "repeat_delay_ms" => "Repeat delay (ms)",
                        "subtitle" => "Subtitle (0 for off)",
                        "source" => "Disc folder, ISO, or drive",
                        "output" => "PNG frame output",
                        "window" => "Window action",
                        "hidden" => "Hidden window",
                        "default_audio_language" => "Audio language",
                        "default_subtitle_language" => "Subtitle language",
                        _ => key,
                    }.to_owned()
                } else if self.operation.kind == "clip_color_match" {
                    match key {
                        "reference" => "Reference clip or picture",
                        "output" if self.operation.action == "export_lut" => "LUT file (.cube)",
                        "output" => "Output file (.mov, .png or .ppm)",
                        "output_dir" => "Output folder for automatic names",
                        "report" => "Optional report (.json)",
                        "match_strength" => "Match strength (0 to 1)",
                        "attributes" => "Attributes (comma separated)",
                        "consistency_window" => "Smoothing window (shots)",
                        "distribution_bins" => "Hue distribution bins",
                        "analysis_frames" => "Analysis frames per clip",
                        "iterations" => "Solver passes",
                        "damping" => "Correction per pass (above 0 to 1)",
                        "contrast_damping" => "Contrast per pass (above 0 to 1)",
                        "lut_edge" => "LUT samples per edge",
                        "workers" => "Workers (0 for automatic)",
                        "frame" => "Frame (from zero)",
                        "timestamp_ms" => "Timestamp (ms)",
                        "timestamp_seconds" => "Timestamp (seconds)",
                        _ => key,
                    }.to_owned()
                } else if self.operation.kind == "photo_slideshow" {
                    match key {
                        "output" => "Movie file (.mp4 or .mov)", "folder" => "Photo folder",
                        "soundtrack" => "Soundtrack (optional)", "duration_ms" => "Time per photo (ms)",
                        "transition_ms" => "Transition length (ms)", "zoom_start" => "Starting zoom (%)",
                        "zoom_end" => "Ending zoom (%)", "pan_x" => "Horizontal travel (%)",
                        "pan_y" => "Vertical travel (%)", "fps" => "Frames per second",
                        "denominator" => "Rate denominator", "width" => "Width (pixels)", "height" => "Height (pixels)",
                        "fade_in_ms" => "Sound fade in (ms)", "fade_out_ms" => "Sound fade out (ms)", other => other,
                    }.to_owned()
                } else if self.operation.action == "menu_picture" {
                    match key {
                        "output" => "PNG output", "button" => "Button (from zero)",
                        "millis" => "Time (ms)", "menu_title" => "Title set (zero for disc menu)",
                        "menu_number" => "Menu number", _ => key,
                    }.to_owned()
                } else if self.operation.kind == "premiere_ingest" && key == "frame_rate" {
                    "Frame rate (fps or num/den)".to_owned()
                } else if self.operation.kind == "premiere_ingest"
                    && key == "mkv_metadata_limit_bytes"
                {
                    "MKV metadata limit (bytes, 0=uncapped)".to_owned()
                } else { key.replace('_', " ") };
                self.operation_field(c, fx, fy, col, key, &label);
            }
        }
        if fields.len() > 9 {
            let pages = fields.len().div_ceil(9);
            let previous_fields =
                format!("op:fields:{}", self.operation.field_page.saturating_sub(1));
            let next_fields = format!("op:fields:{}", self.operation.field_page + 1);
            self.btn(
                c,
                x + width - 178,
                top - 42,
                70,
                32,
                if self.operation.field_page > 0 {
                    &previous_fields
                } else {
                    ""
                },
                "Fields ‹",
                0,
            );
            self.btn(
                c,
                x + width - 100,
                top - 42,
                70,
                32,
                if self.operation.field_page + 1 < pages {
                    &next_fields
                } else {
                    ""
                },
                "Fields ›",
                0,
            );
        }
        let mut submit_y = top + ((visible + 2) / 3) as i32 * 70 + 10;
        if self.operation.kind == "dvd_remote" && self.operation.action == "press" {
            let step = (width - 40) / 8;
            for (i, button) in crate::dvd_remote::BUTTONS.iter().enumerate() {
                let action = format!("op:remote:{button}");
                let label = button.replace('_', " ");
                let selected = self.operation.field("button") == *button;
                self.btn(
                    c, x + 24 + (i % 8) as i32 * step, submit_y + (i / 8) as i32 * 41,
                    step - 8, 35, if self.operation.running { "" } else { &action },
                    &label, if selected { 2 } else { 0 },
                );
            }
            submit_y += 88;
        }
        let submit_y = submit_y.min(h - 122);
        self.btn(
            c,
            x + 24,
            submit_y,
            160,
            40,
            if self.operation.running {
                ""
            } else {
                "op:execute"
            },
            if self.operation.running {
                "Running…"
            } else if self.operation.kind == "autopilot" {
                match self.operation.action {
                    "propose" => "Stage proposal",
                    "accept" if self.operation.effective_bool("execute") => "Accept and export",
                    "plan" if self.operation.effective_bool("execute") => "Save and export",
                    "accept" => "Accept plan",
                    "execute" => "Convert media",
                    "plan" => "Save plan",
                    "undo" => "Undo last plan",
                    _ => "Show status",
                }
            } else if self.operation.kind == "per_app_audio" && self.operation.action == "stop"
                && self.operation.field("label").is_empty()
            {
                "Stop all recordings"
            } else if self.operation.kind == "photo_slideshow" {
                "Export movie"
            } else {
                "Run operation"
            },
            1,
        );
        if self.operation.movie.is_some() {
            self.btn(c, x + 198, submit_y, 160, 40, "op:cancel-movie", "Cancel export", 0);
        } else if self.operation.kind == "color_scopes" && self.operation.action == "grade" {
            let label = if self.operation.color_preview_rx.is_some() { "Updating preview…" }
                else if self.operation.color_frames.is_some() { "View grade + scopes" }
                else { "Preview unavailable" };
            self.btn(c, x + 198, submit_y, 160, 40,
                if self.operation.color_frames.is_some() { "op:color-view" } else { "" }, label, 0);
        } else if self.operation.picture_frame.is_some() {
            let label = if self.operation.kind == "preview_viewport" { "View preview" } else { "View menu" };
            self.btn(c, x + 198, submit_y, 160, 40, "op:menu-view", label, 0);
        } else if self.operation.menu_frame.is_some() {
            let view_label = if self.operation.kind == "dvd_remote" {
                "View picture"
            } else {
                "View menu"
            };
            self.btn(c, x + 198, submit_y, 160, 40, "op:menu-view", view_label, 0);
        } else if self.operation.preview.is_some() {
            self.btn(
                c,
                x + 198,
                submit_y,
                160,
                40,
                "op:preview",
                "Preview output",
                0,
            );
        }
        if self.operation.kind == "jpeg2000" {
            for (idx, cmd) in crate::jpeg2000_widgets::JPEG2000_WIDGET_COMMANDS
                .iter()
                .enumerate()
            {
                let label = crate::jpeg2000_widgets::command_label(cmd).unwrap_or(cmd);
                let action_key = format!("op:jpeg2000:{cmd}");
                let selected = crate::jpeg2000_widgets::command_to_operation_action(cmd)
                    .is_some_and(|a| self.operation.action == a);
                self.btn(
                    c,
                    x + 198 + idx as i32 * 168,
                    submit_y,
                    160,
                    40,
                    if self.operation.running { "" } else { &action_key },
                    label,
                    if selected { 2 } else { 0 },
                );
            }
        }
        if self.operation.kind == "dvd_remote" {
            let win_label = if self.remote_window.is_some() {
                "Close remote"
            } else {
                "Remote window"
            };
            self.btn(
                c,
                x + 366,
                submit_y,
                156,
                40,
                if self.operation.running { "" } else { "op:remote-window" },
                win_label,
                if self.remote_window.is_some() { 2 } else { 0 },
            );
        }
        let probe = serde_json::json!([{"operation":self.operation.kind}]);
        if crate::planner::media_steps(&probe).is_ok() {
            self.btn(c, x + 366, submit_y, 150, 40, "op:step", "Add step", 0);
        }
        if !self.operation.steps.is_empty() {
            self.btn(
                c,
                x + 524,
                submit_y,
                176,
                40,
                "op:undo",
                &format!("Undo step   ·   {}", self.operation.steps.len()),
                0,
            );
        }
        if self.operation.kind != "photo_slideshow" {
            self.btn(c, x + 708, submit_y, 130, 40, "op:steps-open", &format!("Steps · {}", self.operation.steps.len()), 0);
        }
        let result_y = submit_y + 48;
        let result_bottom = if self.operation.kind == "scene_collections" {
            h - 44
        } else {
            h - 64
        };
        if result_y < result_bottom {
            if self.operation.kind == "per_app_audio"
                && self.operation.action == "list_sessions"
                && self.operation.last_response.as_ref().is_some_and(|v| v["sessions"].is_array())
            {
                self.draw_audio_sessions(c, x, result_y, width, result_bottom);
                return;
            }
            if self.operation.kind == "color_scopes" && !self.operation.color_preview_error.is_empty() {
                c.txt(x + 108, result_y, width - 320, &format!("Preview: {}", self.operation.color_preview_error), 13, false, AMBER);
            }
            if self.operation.kind == "color_scopes" && self.operation.action == "grade"
                && self.operation.last_response.is_none() && self.operation.result.is_empty()
            {
                if let Some((graded, scopes)) = &self.operation.color_frames {
                    let half = (width - 72) / 2;
                    let available = result_bottom - result_y - 22;
                    c.txt(x + 24, result_y, half, "Graded picture", 14, true, WHITE);
                    c.txt(x + 48 + half, result_y, half, "Post-grade scopes", 14, true, WHITE);
                    draw_color_frame(c, graded, x + 24, result_y + 22, half, available);
                    draw_color_frame(c, scopes, x + 48 + half, result_y + 22, half, available);
                    return;
                }
            }
            c.txt(x + 24, result_y, width - 48, "Result", 14, true, WHITE);
            if matches!(self.operation.kind, "network_delivery" | "memory_budget" | "scene_collections") {
                    let start_y = result_y + 24;
                    let max_lines = ((result_bottom - start_y) / 20).max(0) as usize;
                    let formatted = if let Some(response) = self.operation.last_response.as_ref() {
                        if self.operation.kind == "network_delivery" {
                            format_network_delivery_lines(response, max_lines)
                        } else if self.operation.kind == "scene_collections" {
                            format_scene_collections_lines(response)
                                .into_iter()
                                .take(max_lines)
                                .enumerate()
                                .map(|(idx, line)| {
                                    (line, if idx == 0 { WHITE } else { SOFT }, idx == 0)
                                })
                                .collect()
                        } else {
                            format_memory_budget_lines(response, max_lines)
                        }
                    } else if !self.operation.result.is_empty() {
                        let color = if self.operation.result.starts_with("Error:") {
                            AMBER
                        } else if self.operation.running {
                            CYAN
                        } else {
                            SOFT
                        };
                        self.operation
                            .result
                            .lines()
                            .take(max_lines)
                            .map(|line| (line.to_owned(), color, false))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    for (row, (text, color, bold)) in formatted.iter().take(max_lines).enumerate() {
                        c.txt(
                            x + 24,
                            start_y + row as i32 * 20,
                            width - 48,
                            text,
                            13,
                            *bold,
                            *color,
                        );
                    }
            } else {
                let show_watch_status = self.operation.kind == "render_queue"
                    && self
                        .operation
                        .last_response
                        .as_ref()
                        .is_some_and(|v| v["enabled"].is_boolean());
                let status_offset = if show_watch_status { 24 } else { 0 };
                if show_watch_status {
                    if let Some(status) = self.operation.last_response.as_ref() {
                        let watching = status["enabled"] == true;
                        let count = status["ids"].as_array().map_or(0, Vec::len);
                        let errors = status["source_errors"].as_array().map_or(0, Vec::len);
                        c.txt(
                            x + 24,
                            result_y + 22,
                            width - 48,
                            &format!(
                                "Watch {}  ·  {}  ·  {count} jobs  ·  {errors} source errors",
                                if watching { "running" } else { "stopped" },
                                status["directory"].as_str().unwrap_or("No folder")
                            ),
                            13,
                            true,
                            CYAN,
                        );
                    }
                }
                let queue_summary = if self.operation.kind == "render_queue" {
                    self.operation
                        .last_response
                        .as_ref()
                        .and_then(|v| v.get("queue"))
                        .filter(|v| v.is_object())
                } else {
                    None
                };
                let queue_offset = if queue_summary.is_some() { 44 } else { 0 };
                if let Some(queue) = queue_summary {
                    let counts = [
                        "queued",
                        "running",
                        "waiting",
                        "completed",
                        "dead_lettered",
                        "cancelled",
                    ]
                    .iter()
                    .map(|key| format!("{key}: {}", queue[key].as_u64().unwrap_or(0)))
                    .collect::<Vec<_>>()
                    .join("   ");
                    c.txt(x + 24, result_y + 22 + status_offset, width - 48, &counts, 13, true, CYAN);
                    let eta = queue["eta_ms"]
                        .as_u64()
                        .map(|n| format!("{}s", n / 1000))
                        .unwrap_or_else(|| "—".into());
                    c.txt(
                        x + 24,
                        result_y + 42 + status_offset,
                        width - 48,
                        &format!(
                            "Depth {}   ETA {}   Throughput {}/hour",
                            queue["depth"].as_u64().unwrap_or(0),
                            eta,
                            queue["throughput_per_hour"]
                                .as_f64()
                                .map(|n| format!("{n:.1}"))
                                .unwrap_or_else(|| "—".into())
                        ),
                        13,
                        false,
                        SOFT,
                    );
                }
                let progress_offset = if self.operation.kind == "disc_mastering"
                    && self.operation.progress.is_some()
                {
                    if let Some(ref prog) = self.operation.progress {
                        let frac = if prog.total > 0 {
                            (prog.done.min(prog.total) as f64) / (prog.total as f64)
                        } else {
                            0.0
                        };
                        c.txt(
                            x + 24,
                            result_y + 20,
                            width - 48,
                            &format!("{}  ·  {:.0}%", prog.detail, frac * 100.0),
                            13,
                            true,
                            CYAN,
                        );
                        let bar_w = (width - 48).max(120);
                        c.panel(x + 24, result_y + 40, bar_w, 10, 4, FIELD, LINE);
                        let fill_w = ((bar_w as f64) * frac).round() as i32;
                        if fill_w > 0 {
                            c.panel(x + 24, result_y + 40, fill_w.min(bar_w), 10, 4, CYAN, CYAN);
                        }
                    }
                    36
                } else {
                    0
                };
                let lines_y = result_y + 24 + status_offset + queue_offset + progress_offset;
                let rendered = operation_result_lines(
                    self.operation.kind,
                    self.operation.last_response.as_ref(),
                    &self.operation.result,
                );
                if let Some((lines, label)) = rendered {
                    let per_page = ((h - 68 - lines_y) / 20).max(1) as usize;
                    let page = self
                        .operation
                        .job_page
                        .min(lines.len().saturating_sub(1) / per_page);
                    if lines.len() > per_page {
                        self.btn(
                            c,
                            x + width - 178,
                            result_y,
                            70,
                            32,
                            &format!("op:jobs:{}", page.saturating_sub(1)),
                            &format!("{label} ‹"),
                            0,
                        );
                        self.btn(
                            c,
                            x + width - 100,
                            result_y,
                            70,
                            32,
                            &format!("op:jobs:{}", page + 1),
                            &format!("{label} ›"),
                            0,
                        );
                    }
                    for (row, line) in lines
                        .iter()
                        .skip(page * per_page)
                        .take(per_page)
                        .enumerate()
                    {
                        let color = if line.starts_with("Condition: unavailable")
                            || line.starts_with("Condition: unmeasured")
                            || line.starts_with("Fault:")
                            || line.starts_with("Error:")
                            || line.starts_with("Warning:")
                            || line.starts_with("Missing:")
                            || line.starts_with("Missing title:")
                        {
                            AMBER
                        } else if row == 0
                            && matches!(
                                self.operation.kind,
                                "disc_identify"
                                    | "drive_watch"
                                    | "drive_health"
                                    | "replay_save"
                                    | "crash_safe_recover"
                                    | "recording_recovery_prompt"
                                    | "recording_pause"
                                    | "studio_status"
                                    | "hw_encoder_tuning"
                                    | "workload_scheduler"
                                    | "accel_kernels"
                                    | "codec_widgets"
                                    | "autopilot"
                                    | "library_catalog"
                                    | "per_app_audio"
                                    | "output_projector"
                                    | "layout_scaling"
                                    | "vhs_calibration"
                                    | "vhs_restore"
                                    | "legacy_intake"
                                    | "radio_podcast"
                                    | "restore_presets"
                                    | "color_scopes"
                                    | "clip_color_match"
                                    | "video_stabilizer"
                                    | "timecode_slate"
                                    | "render_delay"
                                    | "streaming_outputs"
                                    | "transport_rist"
                                    | "disc_mastering"
                                    | "live_chapter_markers"
                                    | "audio_loudness"
                                    | "audio_mastering"
                                    | "audio_route"
                            )
                        {
                            CYAN
                        } else {
                            SOFT
                        };
                        c.txt(
                            x + 24,
                            lines_y + row as i32 * 20,
                            width - 48,
                            line,
                            13,
                            false,
                            color,
                        );
                    }
                } else {
                    for (line, text) in self
                        .operation
                        .result
                        .lines()
                        .take(((h - 68 - lines_y) / 20).max(0) as usize)
                        .enumerate()
                    {
                        c.txt(
                            x + 24,
                            lines_y + line as i32 * 20,
                            width - 48,
                            text,
                            13,
                            false,
                            if text.starts_with("Error:") {
                                AMBER
                            } else {
                                SOFT
                            },
                        );
                    }
                }
            }
        }
    }
}

fn format_bytes_human(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes >= (1u64 << 30) {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes >= (1u64 << 20) {
        format!("{:.2} MiB", bytes as f64 / MIB)
    } else if bytes >= (1u64 << 10) {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_ceiling_human(bytes: u64) -> String {
    if bytes == crate::memory_budget::UNBOUNDED_CEILING {
        "Unbounded".to_owned()
    } else {
        format_bytes_human(bytes)
    }
}

fn format_network_delivery_lines(
    value: &OperationValue,
    max_lines: usize,
) -> Vec<(String, u32, bool)> {
    let mut lines: Vec<(String, u32, bool)> = Vec::new();
    if let Some(destination) = value.get("destination").and_then(OperationValue::as_str) {
        let verified = value["verified"].as_bool().unwrap_or(false);
        let kind = value["kind"].as_str().unwrap_or("local");
        let size = value["size"].as_u64().unwrap_or(0);
        let chunks = value["chunks"].as_u64().unwrap_or(0);
        let attempts = value["attempts"].as_u64().unwrap_or(0);
        let resumed = if value["resumed"].as_bool().unwrap_or(false) {
            "  ·  Resumed"
        } else {
            ""
        };
        lines.push((
            format!(
                "Deliver: {}  ·  Target: {}  ·  Size: {} ({} B)  ·  Chunks: {}  ·  Attempts: {}{}",
                if verified { "Verified" } else { "Unverified" },
                kind,
                format_bytes_human(size),
                size,
                chunks,
                attempts,
                resumed
            ),
            if verified { GREEN } else { AMBER },
            true,
        ));
        lines.push((format!("Destination: {destination}"), SOFT, false));
        if let Some(source) = value.get("source").and_then(OperationValue::as_str) {
            lines.push((format!("Source: {source}"), SOFT, false));
        }
        if let Some(digest) = value.get("digest").and_then(OperationValue::as_str) {
            lines.push((format!("SHA-256: {digest}"), SOFT, false));
        }
        let job = value["job"].as_str().unwrap_or("—");
        let share = value["network_root"]
            .as_str()
            .map(|root| format!("  ·  Share: {root}"))
            .unwrap_or_default();
        lines.push((format!("Job: {job}{share}"), SOFT, false));
        return lines;
    }
    if let Some(files) = value.get("files").and_then(OperationValue::as_array) {
        let verified = value["verified"].as_u64().unwrap_or(0);
        let failed = value["failed"].as_u64().unwrap_or(0);
        let untracked = value["untracked"].as_u64().unwrap_or(0);
        let kind = value["kind"].as_str().unwrap_or("local");
        let fstype = value["fstype"]
            .as_str()
            .map(|fs| format!(" ({fs})"))
            .unwrap_or_default();
        lines.push((
            format!(
                "Verify: {verified} verified  ·  {failed} failed  ·  {untracked} untracked  ·  Target: {kind}{fstype}"
            ),
            if failed > 0 { AMBER } else { GREEN },
            true,
        ));
        let root = value["root"].as_str().unwrap_or("—");
        let free = value["free_bytes"]
            .as_u64()
            .map(format_bytes_human)
            .unwrap_or_else(|| "—".to_owned());
        lines.push((format!("Folder: {root}  ·  Free space: {free}"), SOFT, false));
        if files.is_empty() {
            lines.push(("No files found in destination folder.".to_owned(), SOFT, false));
            return lines;
        }
        let file_slots = max_lines.saturating_sub(lines.len());
        let needs_overflow = files.len() > file_slots && file_slots > 0;
        let show = if needs_overflow {
            file_slots.saturating_sub(1)
        } else {
            file_slots.min(files.len())
        };
        for file in files.iter().take(show) {
            let name = file["name"].as_str().unwrap_or("—");
            let size = file["size"].as_u64().unwrap_or(0);
            let ok = file["verified"].as_bool().unwrap_or(false);
            let tracked = !file["job"].is_null();
            let (tag, color) = if ok {
                ("OK", GREEN)
            } else if !tracked {
                ("UNTRACKED", SOFT)
            } else {
                ("FAILED", AMBER)
            };
            let digest = file["digest"].as_str().unwrap_or("");
            let digest_text = if digest.len() >= 16 {
                format!("{}…", &digest[..16])
            } else if digest.is_empty() {
                "missing".to_owned()
            } else {
                digest.to_owned()
            };
            let note = file["note"].as_str().unwrap_or("");
            lines.push((
                format!(
                    "{tag}  {name}  ·  {}  ·  sha256 {digest_text}  ·  {note}",
                    format_bytes_human(size)
                ),
                color,
                false,
            ));
        }
        if needs_overflow {
            lines.push((
                format!("… and {} more file(s)", files.len() - show),
                SOFT,
                false,
            ));
        }
        return lines;
    }
    if let Some(jobs) = value.get("jobs").and_then(OperationValue::as_array) {
        lines.push((
            format!("Recover: {} delivery job(s) inspected", jobs.len()),
            CYAN,
            true,
        ));
        if jobs.is_empty() {
            lines.push((
                "No interrupted or recorded delivery jobs found.".to_owned(),
                SOFT,
                false,
            ));
            return lines;
        }
        let slots = max_lines.saturating_sub(lines.len());
        for job in jobs.iter().take(slots) {
            let id = job["job"].as_str().unwrap_or("—");
            let action = job["action"].as_str().unwrap_or("—");
            let note = job["note"].as_str().unwrap_or("");
            lines.push((format!("{action}  ·  Job {id}  ·  {note}"), SOFT, false));
        }
        return lines;
    }
    lines.push((
        "Network delivery operation completed.".to_owned(),
        SOFT,
        false,
    ));
    lines
}

fn format_runtime_limits_line(runtime: &OperationValue) -> Option<String> {
    if !runtime.is_object() {
        return None;
    }
    let cores = runtime["cpu_cores"].as_u64()?;
    let encodes = runtime["parallel_encodes"].as_u64().unwrap_or(1);
    let ring = runtime["replay_ring_bytes"]
        .as_u64()
        .map(format_ceiling_human)
        .unwrap_or_else(|| "—".to_owned());
    let chunk = runtime["io_chunk_bytes"]
        .as_u64()
        .map(format_bytes_human)
        .unwrap_or_else(|| "—".to_owned());
    let caps = if runtime["software_caps_lifted"].as_bool().unwrap_or(false) {
        "Lifted (YOLO)"
    } else {
        "Active"
    };
    Some(format!(
        "Runtime: {cores} CPU cores  ·  Parallel encodes: {encodes}  ·  Replay ring: {ring}  ·  I/O chunk: {chunk}  ·  Caps: {caps}"
    ))
}

fn neutral_collection_format_label(raw: &str) -> &str {
    match raw {
        "disc-library.scene-collection" | "studio_json" => "studio scene collection",
        "disc-library.profile" => "studio profile",
        "interchange.scene-collection" | "interchange_json" => "interchange scene collection",
        "interchange.profile" => "interchange profile",
        "" => "—",
        other => match crate::scene_collections::normalize_export_format(other) {
            Some("studio_json") => "studio scene collection",
            Some("interchange_json") => "interchange scene collection",
            _ => other,
        },
    }
}

fn format_scene_collections_lines(value: &OperationValue) -> Vec<String> {
    let mut lines = Vec::new();
    let action = value["action"].as_str().unwrap_or("");
    match action {
        "list" => {
            let collections = value["collections"].as_array().cloned().unwrap_or_default();
            push_wrapped(
                &mut lines,
                format!(
                    "Collections: {}  ·  Profiles: {}",
                    value["count"].as_u64().unwrap_or(collections.len() as u64),
                    value["profile_count"]
                        .as_u64()
                        .unwrap_or_else(|| value["profiles"].as_array().map_or(0, |p| p.len() as u64))
                ),
            );
            for entry in collections {
                let name = entry["name"].as_str().unwrap_or("—");
                let mut summary = format!(
                    "Collection: {}  ·  scenes: {}  ·  sources: {}  ·  profiles: {}",
                    name,
                    entry["scenes"].as_u64().unwrap_or(0),
                    entry["sources"].as_u64().unwrap_or(0),
                    entry["profiles"].as_u64().unwrap_or(0),
                );
                if let Some(active) = entry["active_scene"].as_str() {
                    summary.push_str(&format!("  ·  scene: {active}"));
                }
                if let Some(active) = entry["active_profile"].as_str() {
                    summary.push_str(&format!("  ·  profile: {active}"));
                }
                push_wrapped(&mut lines, summary);
            }
            if let Some(profiles) = value["profiles"].as_array() {
                for profile in profiles {
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Profile: {}  ·  {}x{}  ·  codec: {}",
                            profile["name"].as_str().unwrap_or("—"),
                            profile["video"]["width"].as_u64().unwrap_or(0),
                            profile["video"]["height"].as_u64().unwrap_or(0),
                            profile["encoder"]["codec"]
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .unwrap_or("auto"),
                        ),
                    );
                }
            }
        }
        "create" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Created collection {}  ·  scenes: {}",
                    value["name"].as_str().unwrap_or("—"),
                    value["scenes"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(active) = value["active_scene"].as_str() {
                push_wrapped(&mut lines, format!("Initial scene: {active}"));
            }
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "show" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Collection: {}  ·  scenes: {}  ·  sources: {}  ·  profiles: {}",
                    value["name"].as_str().unwrap_or("—"),
                    value["scenes"].as_u64().unwrap_or(0),
                    value["sources"].as_u64().unwrap_or(0),
                    value["profiles"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(scenes) = value["collection"]["scenes"].as_array() {
                for scene in scenes {
                    let count = scene["items"].as_array().map_or(0, |items| items.len());
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Scene: {}  ·  sources: {}",
                            scene["name"].as_str().unwrap_or("—"),
                            count
                        ),
                    );
                }
            }
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "export" => {
            let fmt = neutral_collection_format_label(value["format"].as_str().unwrap_or(""));
            push_wrapped(
                &mut lines,
                format!(
                    "Exported {} as {}  ·  {} scenes  ·  {} sources  ·  {} bytes",
                    value["name"].as_str().unwrap_or("—"),
                    fmt,
                    value["scenes"].as_u64().unwrap_or(0),
                    value["sources"].as_u64().unwrap_or(0),
                    value["bytes"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
            if let Some(sha) = value["sha256"].as_str() {
                push_wrapped(&mut lines, format!("SHA-256: {sha}"));
            }
        }
        "import" => {
            let fmt = neutral_collection_format_label(value["format"].as_str().unwrap_or(""));
            push_wrapped(
                &mut lines,
                format!(
                    "Imported {} ({})  ·  {} scenes  ·  {} sources",
                    value["name"].as_str().unwrap_or("—"),
                    fmt,
                    value["scenes"].as_u64().unwrap_or(0),
                    value["sources"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(saved) = value["saved"].as_str() {
                push_wrapped(&mut lines, format!("Saved: {saved}"));
            }
            if let Some(unmapped) = value["unmapped_sources"].as_array() {
                for entry in unmapped {
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Needs mapping: {}  ·  type: {}  ·  scene: {}",
                            entry["name"].as_str().unwrap_or("—"),
                            entry["source_id"].as_str().unwrap_or("—"),
                            entry["scene"].as_str().unwrap_or("unassigned"),
                        ),
                    );
                }
            }
            if let Some(unassigned) = value["unassigned_sources"].as_array() {
                for entry in unassigned {
                    push_wrapped(
                        &mut lines,
                        format!(
                            "Unassigned source: {}  ·  type: {}",
                            entry["name"].as_str().unwrap_or("—"),
                            entry["source_id"].as_str().unwrap_or("—"),
                        ),
                    );
                }
            }
        }
        "duplicate" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Duplicated {} as {}  ·  {} scenes",
                    value["source"].as_str().unwrap_or("—"),
                    value["name"].as_str().unwrap_or("—"),
                    value["scenes"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "rename" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Renamed {} to {}",
                    value["from"].as_str().unwrap_or("—"),
                    value["name"].as_str().unwrap_or("—"),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "delete" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Archived collection {}",
                    value["name"].as_str().unwrap_or("—")
                ),
            );
            if let Some(archived) = value["archived"].as_str() {
                push_wrapped(&mut lines, format!("Archive: {archived}"));
            } else if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Removed: {path}"));
            }
        }
        "switch" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Active collection: {}  ·  {} scenes  ·  {} sources",
                    value["name"].as_str().unwrap_or("—"),
                    value["scenes"].as_u64().unwrap_or(0),
                    value["sources"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(profile) = value["active_profile"].as_str() {
                push_wrapped(&mut lines, format!("Profile: {profile}"));
            }
            if let Some(scene) = value["active_scene"].as_str() {
                push_wrapped(&mut lines, format!("Scene: {scene}"));
            }
        }
        "detect_missing" => {
            let missing = value["missing"].as_array().cloned().unwrap_or_default();
            if missing.is_empty() {
                push_wrapped(
                    &mut lines,
                    format!(
                        "All media paths exist for {}",
                        value["collection"].as_str().unwrap_or("—")
                    ),
                );
            } else {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Missing files in {}: {}",
                        value["collection"].as_str().unwrap_or("—"),
                        missing.len()
                    ),
                );
                for entry in missing {
                    let mut line = format!(
                        "{}  ·  {}  ·  {}  ·  {}",
                        entry["scene"].as_str().unwrap_or("—"),
                        entry["source"].as_str().unwrap_or("—"),
                        entry["field"].as_str().unwrap_or("—"),
                        entry["path"].as_str().unwrap_or("—"),
                    );
                    if let Some(candidate) = entry["candidate"].as_str() {
                        line.push_str(&format!("  ·  candidate: {candidate}"));
                    }
                    push_wrapped(&mut lines, line);
                }
            }
        }
        "relink" => {
            let relinked = value["relinked"].as_array().cloned().unwrap_or_default();
            let remaining = value["still_missing"].as_array().cloned().unwrap_or_default();
            push_wrapped(
                &mut lines,
                format!(
                    "Relinked: {}  ·  Remaining: {}{}",
                    relinked.len(),
                    remaining.len(),
                    if value["dry_run"].as_bool().unwrap_or(false) {
                        "  ·  dry run"
                    } else {
                        ""
                    }
                ),
            );
            for entry in relinked {
                push_wrapped(
                    &mut lines,
                    format!(
                        "{}  ·  {}  ->  {}",
                        entry["source"].as_str().unwrap_or("—"),
                        entry["from"].as_str().unwrap_or("—"),
                        entry["to"].as_str().unwrap_or("—"),
                    ),
                );
            }
            for entry in remaining {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Still missing: {}  ·  {}  ·  {}",
                        entry["scene"].as_str().unwrap_or("—"),
                        entry["source"].as_str().unwrap_or("—"),
                        entry["path"].as_str().unwrap_or("—"),
                    ),
                );
            }
        }
        "profiles_list" => {
            let profiles = value["profiles"].as_array().cloned().unwrap_or_default();
            push_wrapped(&mut lines, format!("Profiles: {}", profiles.len()));
            for profile in profiles {
                push_wrapped(
                    &mut lines,
                    format!(
                        "Profile: {}  ·  {}x{}  ·  codec: {}",
                        profile["name"].as_str().unwrap_or("—"),
                        profile["video"]["width"].as_u64().unwrap_or(0),
                        profile["video"]["height"].as_u64().unwrap_or(0),
                        profile["encoder"]["codec"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .unwrap_or("auto"),
                    ),
                );
            }
        }
        "profiles_create" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Created profile {}",
                    value["name"].as_str().unwrap_or("—"),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "profiles_duplicate" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Duplicated profile {} as {}",
                    value["source"].as_str().unwrap_or("—"),
                    value["name"].as_str().unwrap_or("—"),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "profiles_rename" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Renamed profile {} to {}",
                    value["from"].as_str().unwrap_or("—"),
                    value["name"].as_str().unwrap_or("—"),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "profiles_delete" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Archived profile {}",
                    value["name"].as_str().unwrap_or("—"),
                ),
            );
            if let Some(archived) = value["archived"].as_str() {
                push_wrapped(&mut lines, format!("Archive: {archived}"));
            } else if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Removed: {path}"));
            }
        }
        "profiles_export" => {
            let fmt = neutral_collection_format_label(value["format"].as_str().unwrap_or(""));
            push_wrapped(
                &mut lines,
                format!(
                    "Exported profile {} as {}  ·  {} bytes",
                    value["name"].as_str().unwrap_or("—"),
                    fmt,
                    value["bytes"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        "profiles_import" => {
            push_wrapped(
                &mut lines,
                format!(
                    "Imported profile {}",
                    value["name"].as_str().unwrap_or("—")
                ),
            );
            if let Some(saved) = value["saved"].as_str() {
                push_wrapped(&mut lines, format!("Saved: {saved}"));
            }
        }
        "profiles_apply" => {
            let profile = value["profile"].as_str().unwrap_or("—");
            if let Some(col) = value["collection"].as_str() {
                push_wrapped(&mut lines, format!("Applied profile {profile} to {col}"));
            } else {
                push_wrapped(&mut lines, format!("Applied standalone profile {profile}"));
            }
            push_wrapped(
                &mut lines,
                format!(
                    "Video: {}x{} @ {}/{} fps  ·  Audio: {} Hz ({} ch)",
                    value["video"]["width"].as_u64().unwrap_or(0),
                    value["video"]["height"].as_u64().unwrap_or(0),
                    value["video"]["frame_rate_numerator"].as_u64().unwrap_or(0),
                    value["video"]["frame_rate_denominator"].as_u64().unwrap_or(1),
                    value["audio"]["sample_rate_hz"].as_u64().unwrap_or(0),
                    value["audio"]["channels"].as_u64().unwrap_or(0),
                ),
            );
            if let Some(applied) = value["applied_settings"].as_object() {
                push_wrapped(
                    &mut lines,
                    format!("Studio settings updated: {} field(s)", applied.len()),
                );
            }
            if let Some(path) = value["path"].as_str() {
                push_wrapped(&mut lines, format!("Path: {path}"));
            }
        }
        other => {
            if !other.is_empty() {
                push_wrapped(&mut lines, format!("Scene collections action: {other}"));
            }
        }
    }
    lines
}

fn format_memory_budget_lines(
    value: &OperationValue,
    _max_lines: usize,
) -> Vec<(String, u32, bool)> {
    let mut lines: Vec<(String, u32, bool)> = Vec::new();
    if let (Some(err), Some(binding)) = (
        value.get("error").and_then(OperationValue::as_str),
        value.get("binding").and_then(OperationValue::as_str),
    ) {
        let name = value["name"].as_str().unwrap_or("—");
        let requested_sys = value["system_bytes"].as_u64().unwrap_or(0);
        let requested_acc = value["accelerator_bytes"].as_u64().unwrap_or(0);
        let ceiling = value["ceiling"].as_u64().unwrap_or(0);
        let resident = value["resident"].as_u64().unwrap_or(0);
        lines.push((
            format!("Refused: {err}  ·  Module: {name}  ·  Binding: {binding}"),
            AMBER,
            true,
        ));
        lines.push((
            format!(
                "Requested: {} system / {} accelerator  ·  Ceiling: {}  ·  Resident: {}",
                format_bytes_human(requested_sys),
                format_bytes_human(requested_acc),
                format_ceiling_human(ceiling),
                format_bytes_human(resident),
            ),
            SOFT,
            false,
        ));
        return lines;
    }
    if value.get("effective").is_some() {
        let mode = value["mode"].as_str().unwrap_or("Standard");
        let ceiling = value["ceiling"].as_str().unwrap_or("Automatic");
        let source = value["ceiling_source"].as_str().unwrap_or("auto");
        let bounded = if value["bounded"].as_bool().unwrap_or(false) {
            "yes"
        } else {
            "no"
        };
        let sys_ceil = value["system_ceiling"].as_u64().unwrap_or(0);
        let acc_ceil = value["accelerator_ceiling"].as_u64().unwrap_or(0);
        let reserve = value["effective_reserve_bytes"]
            .as_u64()
            .or_else(|| value["reserve_bytes"].as_u64())
            .unwrap_or(0);
        let measured = &value["measured"];
        let host_total = measured["system_total"].as_u64().unwrap_or(0);
        let host_avail = measured["system_available"].as_u64().unwrap_or(0);
        let unified = if measured["unified"].as_bool().unwrap_or(false) {
            "yes"
        } else {
            "no"
        };
        lines.push((
            format!("Policy: {mode} mode  ·  Ceiling: {ceiling} ({source})  ·  Bounded: {bounded}"),
            CYAN,
            true,
        ));
        lines.push((
            format!(
                "System ceiling: {}  ·  Reserve: {}  ·  Accelerator ceiling: {}",
                format_ceiling_human(sys_ceil),
                format_bytes_human(reserve),
                format_ceiling_human(acc_ceil),
            ),
            SOFT,
            false,
        ));
        lines.push((
            format!(
                "Host memory: {} total  ·  {} available  ·  Unified: {unified}",
                format_bytes_human(host_total),
                format_bytes_human(host_avail),
            ),
            SOFT,
            false,
        ));
        if let Some(runtime_line) = format_runtime_limits_line(&value["runtime"]) {
            lines.push((runtime_line, SOFT, false));
        }
        return lines;
    }
    let has_nested_status = value.get("status").is_some_and(OperationValue::is_object);
    if has_nested_status {
        let evicted = value["evicted"]
            .as_array()
            .map(|items| {
                let names: Vec<_> = items.iter().filter_map(OperationValue::as_str).collect();
                if names.is_empty() {
                    "none".to_owned()
                } else {
                    names.join(", ")
                }
            })
            .unwrap_or_else(|| "none".to_owned());
        if let Some(released) = value.get("released").and_then(OperationValue::as_bool) {
            let name = value["name"].as_str().unwrap_or("—");
            lines.push((
                format!(
                    "Unload module: {name}  ·  Released: {}",
                    if released { "yes" } else { "not resident" }
                ),
                CYAN,
                true,
            ));
        } else if let Some(resident) = value.get("resident").and_then(OperationValue::as_bool) {
            let name = value["name"].as_str().unwrap_or("—");
            lines.push((
                format!(
                    "Touch module: {name}  ·  Resident: {}",
                    if resident { "yes" } else { "no" }
                ),
                CYAN,
                true,
            ));
        } else if let Some(name) = value.get("name").and_then(OperationValue::as_str) {
            let res_sys = value["resident_system"].as_u64().unwrap_or(0);
            let head_sys = value["headroom_system"].as_u64().unwrap_or(0);
            lines.push((
                format!(
                    "Loaded module: {name}  ·  Resident: {}  ·  Headroom: {}  ·  Evicted: {evicted}",
                    format_bytes_human(res_sys),
                    format_ceiling_human(head_sys),
                ),
                GREEN,
                true,
            ));
        } else if let Some(ceil_sys) = value.get("ceiling_system").and_then(OperationValue::as_u64)
        {
            let mode = value["mode"].as_str().unwrap_or("Standard");
            lines.push((
                format!(
                    "Updated budget: {mode} mode  ·  System ceiling: {}  ·  Evicted: {evicted}",
                    format_ceiling_human(ceil_sys),
                ),
                CYAN,
                true,
            ));
        }
    }
    let status = value.get("status").unwrap_or(value);
    let mode = status["mode"].as_str().unwrap_or("Standard");
    let ceiling = status["ceiling"].as_str().unwrap_or("Automatic");
    let source = status["ceiling_source"].as_str().unwrap_or("auto");
    let over_budget = status["over_budget"].as_bool().unwrap_or(false);
    let sys_ceil = status["system_ceiling"].as_u64().unwrap_or(0);
    let acc_ceil = status["accelerator_ceiling"].as_u64().unwrap_or(0);
    let reserve = status["effective_reserve_bytes"]
        .as_u64()
        .or_else(|| status["reserve_bytes"].as_u64())
        .unwrap_or(0);
    let configured_note = status["ceiling_bytes"]
        .as_u64()
        .map(|b| format!(" ({b} B)"))
        .unwrap_or_default();
    let measured = &status["measured"];
    let host_total = measured["system_total"].as_u64().unwrap_or(0);
    let host_avail = measured["system_available"].as_u64().unwrap_or(0);
    let unified = if measured["unified"].as_bool().unwrap_or(false) {
        "yes"
    } else {
        "no"
    };
    let res_sys = status["resident_system"].as_u64().unwrap_or(0);
    let res_acc = status["resident_accelerator"].as_u64().unwrap_or(0);
    let head_sys = status["headroom_system"].as_u64().unwrap_or(0);
    let modules = status["modules"].as_array();
    let mod_count = modules.map_or(0, Vec::len);
    let mod_summary = match modules {
        Some(list) if !list.is_empty() => list
            .iter()
            .take(5)
            .map(|m| {
                let n = m["name"].as_str().unwrap_or("—");
                let sb = m["system_bytes"].as_u64().unwrap_or(0);
                format!("{n} ({})", format_bytes_human(sb))
            })
            .collect::<Vec<_>>()
            .join(", "),
        _ => "none".to_owned(),
    };
    lines.push((
        format!(
            "Memory budget: {mode} mode  ·  Ceiling: {ceiling} ({source})  ·  {}",
            if over_budget {
                "Over budget"
            } else {
                "Within budget"
            }
        ),
        if over_budget { AMBER } else { CYAN },
        !has_nested_status,
    ));
    lines.push((
        format!(
            "System ceiling: {}{configured_note}  ·  Reserve: {}  ·  Accelerator ceiling: {}",
            format_ceiling_human(sys_ceil),
            format_bytes_human(reserve),
            format_ceiling_human(acc_ceil),
        ),
        SOFT,
        false,
    ));
    lines.push((
        format!(
            "Host memory: {} total  ·  {} available  ·  Unified: {unified}",
            format_bytes_human(host_total),
            format_bytes_human(host_avail),
        ),
        SOFT,
        false,
    ));
    lines.push((
        format!(
            "Resident: {} system  ·  {} accelerator  ·  Headroom: {}",
            format_bytes_human(res_sys),
            format_bytes_human(res_acc),
            format_ceiling_human(head_sys),
        ),
        SOFT,
        false,
    ));
    if let Some(runtime_line) = format_runtime_limits_line(&status["runtime"]) {
        lines.push((runtime_line, SOFT, false));
    }
    lines.push((format!("Modules ({mod_count}): {mod_summary}"), SOFT, false));
    lines
}

#[cfg(test)]
mod operation_tests {
    #[test]
    fn spherical_video_controls_render_and_recover() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("spherical-panel");
        let source = data.path.join("panorama.mp4");
        let output = data.path.join("mesh.mp4");
        let clip = crate::footage::Clip {
            width: 96, height: 64, fps: (25, 1), audio: Vec::new(),
            frames: (0..4).map(|t| (0..96*64*3).map(|i| ((i/3 + t*9)%256) as u8).collect()).collect(),
        };
        crate::footage::write(&source, &clip, 500).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        let snapshot = |canvas: &mut Canvas, name: &str| {
            if let Some(dir) = std::env::var_os("DISC_SPHERICAL_SNAPSHOTS") {
                fs::write(PathBuf::from(dir).join(name), crate::snapshot_png::encode(1440, 900, canvas.data(), &[])).unwrap();
            }
        };
        app.action("operations_page").unwrap();
        app.action("op:kind:spherical_video").unwrap();
        app.draw(&mut canvas);
        for action in ["op:action:convert", "op:action:reframe", "op:choice:source_projection:equirectangular",
            "op:choice:projection:mesh", "op:choice:projection:cubemap", "op:field:source", "op:field:output"] {
            assert!(app.hits.iter().any(|hit| hit.action == action), "{action}");
        }
        assert!(app.operation.effective_bool("write_metadata"));
        app.action("op:action:convert").unwrap();
        app.action("op:choice:source_projection:equirectangular").unwrap();
        app.action("op:choice:projection:mesh").unwrap();
        for (key, value) in [("source",source.to_str().unwrap()),("output",output.to_str().unwrap())] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        app.draw(&mut canvas);
        snapshot(&mut canvas,"projections.png");
        app.action("op:fields:1").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:field:view_fov"));
        app.action("op:field:view_fov").unwrap();
        app.input("200");
        execute(&mut app, &mut canvas);
        app.draw(&mut canvas);
        snapshot(&mut canvas,"refusal.png");
        assert!(app.operation.result.contains("view_fov"), "{}",app.operation.result);
        assert!(!app.operation.running && !output.exists());
        app.operation.field_mut("view_fov").unwrap().clear();
        app.action("op:field:view_fov").unwrap();
        app.input("90");
        execute(&mut app, &mut canvas);
        app.draw(&mut canvas);
        snapshot(&mut canvas,"conversion.png");
        assert!(!app.operation.running && output.exists(), "{}",app.operation.result);
        assert!(app.hits.iter().any(|hit| hit.action == "op:jobs:1"));
        app.action("op:jobs:1").unwrap();
        app.draw(&mut canvas);
        snapshot(&mut canvas,"details.png");
        assert!(app.hits.iter().any(|hit| hit.action == "op:jobs:0"));
        app.action("op:jobs:0").unwrap();
        let movie = crate::footage::read(&output).unwrap();
        assert_eq!((movie.width,movie.height,movie.frames.len()),(96,64,4));
        let inspected = crate::spherical_video::operation(&serde_json::json!({"source":output,"action":"inspect"})).unwrap();
        assert_eq!(inspected["metadata"]["projection"], "mesh");
    }

    #[test]
    fn photo_slideshow_controls_export_and_recover() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("photo-movie");
        let photo = data.path.join("winter.ppm");
        fs::write(&photo, b"P6\n1 1\n255\n\x40\x90\xc0").unwrap();
        fs::write(data.path.join("studio.json"), r#"{"overrides":{"slideshow.width":64,"slideshow.height":32,"slideshow.fps":10}}"#).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:photo_slideshow").unwrap();
        app.draw(&mut canvas);
        let snapshot = |canvas: &mut Canvas, name: &str| {
            if let Some(dir) = std::env::var_os("DISC_SLIDESHOW_TEST_SNAPSHOTS") {
                fs::write(PathBuf::from(dir).join(name), crate::snapshot_png::encode(1200, 750, canvas.data(), &[])).unwrap();
            }
        };
        snapshot(&mut canvas, "auto.png");
        assert!(app.hits.iter().any(|h| h.action == "op:pick:folder"));
        assert!(app.hits.iter().any(|h| h.action == "op:pick:output"));
        assert!(!app.hits.iter().any(|h| h.action == "op:field:fps"));
        assert!(!app.operation.payload().unwrap().contains("codec"));
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.starts_with("Error:"));
        app.action("op:list:images").unwrap();
        app.action("op:cell:path").unwrap();
        app.input(photo.to_str().unwrap());
        app.action("op:cell:duration_ms").unwrap();
        app.input("300");
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        let movie = data.path.join("winter.mp4");
        app.action("op:field:output").unwrap();
        app.input(movie.to_str().unwrap());
        app.action("op:execute").unwrap();
        app.action("op:cancel-movie").unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while app.operation.running {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(5));
            app.draw(&mut canvas);
        }
        assert!(app.operation.result.contains("cancelled"), "{}", app.operation.result);
        assert!(!movie.exists());
        app.action("op:choice:controls:professional").unwrap();
        app.action("op:fields:1").unwrap();
        app.action("op:choice:motion:manual").unwrap();
        app.draw(&mut canvas);
        snapshot(&mut canvas, "professional.png");
        assert!(app.hits.iter().any(|h| h.action == "op:field:zoom_end"));
        app.action("op:fields:2").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:choice:codec:h264"));
        app.action("op:choice:codec:h264").unwrap();
        execute(&mut app, &mut canvas);
        let response = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(response["frames"], 3);
        assert_eq!(response["width"], 64);
        assert_eq!(app.operation.preview.as_ref(), Some(&movie));
        assert_eq!(crate::media_pipeline::mp4::read_tracks(&movie).unwrap()[0].sizes.len(), 3);
        snapshot(&mut canvas, "result.png");
    }

    #[test]
    fn dvd_menu_controls_render_the_chosen_button_and_recover_from_invalid_input() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("disc-menu");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:dvd_nav").unwrap();
        app.draw(&mut canvas);
        for key in ["op:action:play", "op:action:menu_picture"] {
            assert!(app.hits.iter().any(|hit| hit.action == key));
        }
        app.action("op:action:menu_picture").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:choice:state:activated"));
        assert!(!app.hits.iter().any(|hit| hit.action == "op:field:subtitle"));
        let output = data.path.join("menu.png");
        app.action("op:field:output").unwrap();
        app.input(output.to_str().unwrap());
        app.action("op:choice:state:activated").unwrap();
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["state"], "activated");
        assert!(payload.get("title").is_none());
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.starts_with("Error"), "{}", app.operation.result);
        assert!(!output.exists());
        // Also drive the actual authoring fixture when supplied by the media-file run.
        if let Some(root) = std::env::var_os("DISC_MENU_FIXTURE") {
            app.action("op:field:source").unwrap();
            app.input(root.to_str().unwrap());
            execute(&mut app, &mut canvas);
            assert!(app.operation.picture_open, "{}", app.operation.result);
            let frame = app.operation.picture_frame.as_ref().unwrap();
            assert_eq!((frame.width, frame.height), (720, 576));
            let at = (136 * frame.width + 115) * 4;
            assert!(frame.pixels[at] > 200 && frame.pixels[at + 1] < 40);
            assert!(output.is_file());
            let image = crate::snapshot_png::encode(1200, 750, canvas.data(), &[]);
            std::fs::write("bloat/tmp/disc-menu.png", image).unwrap();
            app.action("op:menu-close").unwrap();
        }
        app.action("op:action:play").unwrap();
        let playback: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(playback["title"], 1);
        assert!(playback.get("state").is_none());
    }
    #[test]
    fn dvd_actions_keep_full_size_targets_and_send_only_consumed_fields() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("dvd-actions");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:dvd_nav").unwrap();
        app.operation.source = "/disc".into();
        app.operation.output = "/movie.mp4".into();
        app.draw(&mut canvas);
        for action in widget_list("dvd_nav", "actions") {
            let target = format!("op:action:{action}");
            let hit = app.hits.iter().find(|hit| hit.action == target).expect("DVD action target");
            assert!(hit.w >= 200 && hit.h >= 38, "{target}: {}x{}", hit.w, hit.h);
            assert!(hit.x >= 0 && hit.x + hit.w <= 1200, "{target}");
        }
        app.action("op:action:previous_subtitle").unwrap();
        app.draw(&mut canvas);
        assert!(!app.hits.iter().any(|hit| hit.action == "op:field:output"));
        let nav: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(nav["action"], "previous_subtitle");
        assert!(nav.get("output").is_none());
        app.action("op:action:open_menu").unwrap();
        let menu: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert!(menu.get("output").is_none());
        app.action("op:action:play").unwrap();
        let play: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(play["output"], "/movie.mp4");

        let mut scaled = Canvas::new_scaled(3840, 2160, 2.0);
        app.draw(&mut scaled);
        app.focus = usize::MAX;
        let mut reached = std::collections::BTreeSet::new();
        for _ in 0..app.hits.len() {
            assert!(keyboard_target(&mut app, 9, false).is_none());
            let index = keyboard_target(&mut app, 13, false).unwrap();
            assert_eq!(keyboard_target(&mut app, 32, false), Some(index));
            let hit = &app.hits[index];
            if let Some(action) = hit.action.strip_prefix("op:action:") {
                assert!(hit.w >= 200 && hit.y + hit.h <= 1080);
                reached.insert(action.to_owned());
            }
        }
        for action in widget_list("dvd_nav", "actions") {
            assert!(reached.contains(action), "unreachable DVD action {action}");
        }
    }
    use super::*;
    use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
    fn execute(app: &mut App, canvas: &mut Canvas) {
        app.action("op:execute").unwrap();
        wait_for_operation(app, canvas);
    }
    fn wait_for_operation(app: &mut App, canvas: &mut Canvas) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while app.operation.running {
            assert!(Instant::now() < deadline, "{}", app.operation.result);
            thread::sleep(Duration::from_millis(5));
            app.draw(canvas);
        }
    }

    #[test]
    fn autopilot_controls_file_a_measured_plan_and_undo_it() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-panel");
        let clip = data.path.join("Studio reel.m2v");
        std::fs::write(&clip, generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 32,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 3,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        })).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("settings_page").unwrap();
        app.action("cfg:tab:4").unwrap();
        app.action("cfg:search").unwrap();
        app.input("autopilot");
        app.draw(&mut canvas);
        let off = r#"cfg:set:autopilot:{"peer_access":false}"#;
        assert!(app.hits.iter().any(|hit| hit.action == off));
        app.action(off).unwrap();
        app.action("cfg:search_clear").unwrap();
        assert!(app.apply_studio_json_setting("autopilot", r#"{"peer_access":0}"#).is_err());
        app.action("operations_page").unwrap();
        let index = operation_names().iter().position(|s| *s == "autopilot").unwrap();
        app.action(&format!("op:page:{}", index / 4)).unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:kind:autopilot"));
        app.action("op:kind:autopilot").unwrap();
        app.draw(&mut canvas);
        for action in [
            "op:action:status",
            "op:action:propose",
            "op:action:accept",
            "op:action:execute",
            "op:action:plan",
            "op:action:undo",
            "op:execute",
        ] {
            assert!(app.hits.iter().any(|hit| hit.action == action), "{action}");
        }
        assert!(app.operation.visible_fields().is_empty());
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["filed"], 0);
        app.action("op:action:plan").unwrap();
        app.draw(&mut canvas);
        if let Some(root) = std::env::var_os("DISC_AUTOPILOT_SNAPSHOTS") {
            let path = PathBuf::from(root).join("autopilot.png");
            canvas.save_snapshot(path.to_str().unwrap(), "Autopilot");
        }
        for field in ["op:pick:source", "op:field:source", "op:toggle:peer_access"] {
            assert!(app.hits.iter().any(|hit| hit.action == field), "{field}");
        }
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_none());
        assert!(app.operation.result.contains("no source file"), "{}", app.operation.result);
        assert!(!app.operation.effective_bool("peer_access"));
        app.action("op:toggle:peer_access").unwrap();
        app.action("op:field:source").unwrap();
        app.input(clip.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let response = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(response["peer_access"], true);
        let doc = PathBuf::from(response["decision_document"].as_str().unwrap());
        assert!(doc.is_file());
        let lines = format_autopilot_lines(response);
        assert!(lines[0].contains("32 lines"), "{lines:?}");
        assert!(lines.iter().all(|s| s.chars().count() <= 108 && !s.contains('{')));
        app.action("op:action:status").unwrap();
        assert!(app.operation.visible_fields().is_empty());
        execute(&mut app, &mut canvas);
        let status = app.operation.last_response.as_ref().unwrap();
        assert_eq!(status["filed"], 1);
        assert_eq!(status["peer_access"], false);
        assert!(format_autopilot_lines(status).iter().any(|s| s.contains("Studio reel")));
        app.action("op:action:undo").unwrap();
        assert!(app.operation.visible_fields().is_empty());
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["undone"], "Studio reel");
        assert!(!doc.exists());
        assert!(clip.is_file());
    }

    #[test]
    fn autopilot_panel_reviews_and_exports_a_real_clip_with_typed_settings() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("autopilot-export");
        let clip = data.path.join("Review.m2v");
        std::fs::write(&clip, generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64, height: 32, aspect: VideoAspect::Ratio4x3, frame_count: 4,
            telecined: false, letterboxed: false, luma_level: 104,
        })).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        app.action("operations_page").unwrap();
        app.action("op:kind:autopilot").unwrap();
        app.action("op:action:propose").unwrap();
        app.action("op:field:source").unwrap();
        app.input(clip.to_str().unwrap());
        app.action("op:choice:target:keep").unwrap();
        app.action("op:choice:encoder:software").unwrap();
        app.action("op:toggle:peer_access").unwrap();
        execute(&mut app, &mut canvas);
        let staged = app.operation.last_response.clone().expect(&app.operation.result);
        assert_eq!(staged["status"], "pending_acceptance");
        assert!(format_autopilot_lines(&staged).iter().any(|line| line.contains("MP4") && line.contains("h264")));
        app.action("op:action:accept").unwrap();
        assert_eq!(app.operation.field("proposal_id"), staged["proposal_id"].as_str().unwrap());
        let fields = app.operation.visible_fields();
        let mut reached = std::collections::BTreeSet::new();
        for page in 0..fields.len().div_ceil(9) {
            app.action(&format!("op:fields:{page}")).unwrap();
            app.draw(&mut canvas);
            reached.extend(app.hits.iter().map(|hit| hit.action.clone()));
        }
        for action in ["op:field:crf", "op:field:frame_rate", "op:field:target_bitrate_kbps",
            "op:toggle:constant_frame_rate", "op:toggle:execute"] {
            assert!(reached.contains(action), "{action}");
        }
        for expected in [Some(true), Some(false), None] {
            app.action("op:toggle:constant_frame_rate").unwrap();
            let request: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert_eq!(request["constant_frame_rate"].as_bool(), expected);
        }
        app.action("op:choice:rate_control:crf").unwrap();
        app.action("op:field:crf").unwrap();
        app.input("19.7");
        app.action("op:field:frame_rate").unwrap();
        app.input("24000/1001");
        app.action("op:toggle:execute").unwrap();
        app.action("op:fields:0").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:field:output"));
        let output = data.path.join("Reviewed.mp4");
        app.action("op:field:output").unwrap();
        app.input(output.to_str().unwrap());
        app.draw(&mut canvas);
        if let Some(root) = std::env::var_os("DISC_AUTOPILOT_SNAPSHOTS") {
            let path = PathBuf::from(root).join("review.png");
            canvas.save_snapshot(path.to_str().unwrap(), "Review");
        }
        execute(&mut app, &mut canvas);
        let saved = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(saved["execution"]["verified"], true);
        assert_eq!(saved["execution"]["export"]["rate_control"], "crf");
        assert_eq!(saved["execution"]["export"]["frame_rate"], "24000/1001");
        assert_eq!(saved["plan"]["crf"], 19.7);
        assert!(crate::media_pipeline::mp4::read_tracks(&output).unwrap().iter()
            .any(|t| t.is_video() && t.sizes.len() >= 2));
        app.action("op:action:plan").unwrap();
        assert!(!app.operation.effective_bool("execute"));
        assert_eq!(app.operation.field("output"), "");
    }

    fn audio_panel_snapshot(canvas: &mut Canvas, name: &str) {
        if let Some(root) = std::env::var_os("DISC_AUDIO_PANEL_SNAPSHOTS") {
            let path = PathBuf::from(root).join(format!("{name}.png"));
            canvas.save_snapshot(path.to_str().unwrap(), name);
        }
    }
    #[test]
    fn per_app_audio_form_scopes_targets_codec_options_and_overwrite() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("application-audio-controls");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:per_app_audio").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.action, "status");
        assert!(app.hits.iter().any(|h| h.action == "op:field:label"));
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["status"], "idle");
        app.action("op:action:start").unwrap();
        app.draw(&mut canvas);
        audio_panel_snapshot(&mut canvas, "recording");
        for key in [
            "op:field:pid", "op:field:window", "op:field:executable", "op:toggle:overwrite",
            "op:choice:match_priority:class", "op:choice:match_priority:executable",
            "op:choice:match_priority:title", "op:choice:mode:single_pid",
            "op:choice:mode:include_tree", "op:choice:mode:exclude_from_system_mix",
        ] {
            assert!(app.hits.iter().any(|h| h.action == key), "{key}");
        }
        assert_eq!(app.operation.field("audio_source"), "per_application");
        assert_eq!(app.operation.field("match_priority"), "executable");
        assert_eq!(
            crate::engine_cli::runtime_settings().unwrap().get_text("capture.audio_source").unwrap(),
            "system_loopback"
        );
        app.action("op:execute").unwrap();
        assert!(app.operation.result.contains("one audio target"));
        assert!(!app.operation.running);
        for (key, text) in [
            ("window", "Meeting:Window:chat"), ("label", "Meeting"), ("output", "speech.wav"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(text);
        }
        app.action("op:choice:match_priority:title").unwrap();
        app.action("op:choice:mode:exclude_from_system_mix").unwrap();
        app.action("op:toggle:overwrite").unwrap();
        app.action("op:fields:1").unwrap();
        app.draw(&mut canvas);
        audio_panel_snapshot(&mut canvas, "quality");
        assert!(app.hits.iter().any(|h| h.action == "op:choice:bit_depth:24"));
        assert!(!app.hits.iter().any(|h| h.action == "op:field:bitrate_kbps"));
        app.action("op:choice:bit_depth:24").unwrap();
        app.action("op:field:duration_ms").unwrap();
        app.input("3600001");
        let payload = app.operation.payload().unwrap();
        let input = crate::engine_cli::operation_input("per_app_audio", &payload, true).unwrap();
        assert_eq!(input["audio_source"], "per_application");
        assert_eq!(input["mode"], "exclude_from_system_mix");
        assert_eq!(input["window"], "Meeting:Window:chat");
        assert_eq!(input["match_priority"], "title");
        assert_eq!(input["bit_depth"], 24);
        assert_eq!(input["overwrite"], true);
        assert_eq!(input["duration_ms"], 3600001);
        assert!(input.get("pid").is_none() && input.get("bitrate_kbps").is_none());
        app.action("op:fields:0").unwrap();
        app.action("op:field:output").unwrap();
        app.input("\u{8}\u{8}\u{8}aac");
        assert!(!app.operation.effective_bool("overwrite"));
        app.action("op:choice:format:aac").unwrap();
        app.action("op:fields:1").unwrap();
        app.draw(&mut canvas);
        let defaults: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(defaults["bitrate_kbps"], 192);
        assert!(app.hits.iter().any(|h| h.action == "op:field:bitrate_kbps"));
        assert!(!app.hits.iter().any(|h| h.action == "op:choice:bit_depth:24"));
        app.action("op:field:bitrate_kbps").unwrap();
        app.input("15");
        assert!(app.operation.payload().is_err());
        app.input("\u{8}\u{8}320");
        let aac: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(aac["bitrate_kbps"], 320);
        assert_eq!(aac["output"], "speech.aac");
        assert!(aac.get("bit_depth").is_none() && aac.get("overwrite").is_none());
        // Multichannel layout, custom sample rate and channel map round-trip through the form.
        app.action("op:choice:format:wav").unwrap();
        app.action("op:field:output").unwrap();
        app.input("\u{8}\u{8}\u{8}wav");
        app.action("op:choice:channel_layout:surround_5_1").unwrap();
        app.action("op:field:sample_rate").unwrap();
        app.input("96000");
        let multi = app.operation.payload().unwrap();
        let multi_input = crate::engine_cli::operation_input("per_app_audio", &multi, true).unwrap();
        assert_eq!(multi_input["sample_rate"], 96000);
        assert_eq!(multi_input["channel_layout"], "surround_5_1");
        app.action("op:choice:channel_layout:source").unwrap();
        app.action("op:field:channels").unwrap();
        app.input("6");
        app.action("op:field:channel_map").unwrap();
        app.input("FL, FR, FC, LFE, RL, RR");
        let custom = app.operation.payload().unwrap();
        let custom_input = crate::engine_cli::operation_input("per_app_audio", &custom, true).unwrap();
        assert_eq!(custom_input["channels"], 6);
        assert_eq!(custom_input["channel_map"], serde_json::json!(["FL","FR","FC","LFE","RL","RR"]));
        assert!(custom_input.get("channel_layout").is_none());
        // WAV accepts sample rates above 655,350 Hz (no artificial FLAC ceiling on WAV),
        // while FLAC and AAC retain their real format limits.
        app.action("op:field:sample_rate").unwrap();
        app.input("\u{8}\u{8}\u{8}\u{8}\u{8}768000");
        let wav_high = app.operation.payload().unwrap();
        let wav_high_input = crate::engine_cli::operation_input("per_app_audio", &wav_high, true).unwrap();
        assert_eq!(wav_high_input["sample_rate"], 768_000);
        app.action("op:choice:format:flac").unwrap();
        app.action("op:field:output").unwrap();
        app.input("\u{8}\u{8}\u{8}flac");
        assert!(app.operation.payload().is_err(), "FLAC rejects sample rates above 655350 Hz");
        app.action("op:choice:format:aac").unwrap();
        app.action("op:field:output").unwrap();
        app.input("\u{8}\u{8}\u{8}\u{8}aac");
        assert!(app.operation.payload().is_err(), "AAC rejects sample rates outside ADTS table");
        app.action("op:choice:format:wav").unwrap();
        app.action("op:field:output").unwrap();
        app.input("\u{8}\u{8}\u{8}wav");
        assert!(app.operation.payload().is_ok());
        for action in ["status", "stop"] {
            app.action(&format!("op:action:{action}")).unwrap();
            let value: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert_eq!(value, serde_json::json!({"action": action, "label": "Meeting"}));
        }
        app.action("op:action:list_sessions").unwrap();
        let value: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(value, serde_json::json!({"action":"list_sessions"}));
    }

    #[test]
    fn per_app_audio_session_selection_and_track_labels() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("application-audio-sessions");
        for setting in [
            "capture.per_app_audio_mode=exclude_tree",
            "capture.per_app_audio_bit_depth=32",
            "capture.mute_speakers_while_recording=false",
        ] {
            crate::engine_cli::settings_command(&["--settings-set".into(), setting.into()]).unwrap();
        }
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:per_app_audio").unwrap();
        app.action("op:action:start").unwrap();
        assert!(!app.operation.effective_bool("mute_speakers"));
        app.action("op:field:output").unwrap();
        app.input("music.wav");
        app.action("op:field:executable").unwrap();
        app.input("player");
        let data: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(data["executable"], "player");
        assert_eq!(data["mode"], "single_pid");
        assert_eq!(data["bit_depth"], 32);
        assert!(data.get("match_priority").is_none());
        app.action("op:field:pid").unwrap();
        app.input("17");
        assert!(app.operation.payload().is_err());
        app.action("op:action:list_sessions").unwrap();
        app.operation.last_response = Some(serde_json::json!({
            "status": "ok", "sessions": [{"pid":0, "name":"Unavailable"}, {
                "pid":72,"name":"Player","executable":"player",
                "windows":[{"window":"Music: Track:Player:player"}]
            }]
        }));
        app.draw(&mut canvas);
        audio_panel_snapshot(&mut canvas, "sessions");
        assert!(!app.hits.iter().any(|h| h.action == "op:audio-session:0"));
        assert!(app.hits.iter().any(|h| h.action == "op:audio-session:1"));
        assert!(app.hits.iter().any(|h| h.action == "op:audio-session:1:executable"));
        assert!(app.hits.iter().any(|h| h.action == "op:audio-session:1:window:0"));
        let sessions = app.operation.last_response.clone();
        app.action("op:audio-session:1:window:0").unwrap();
        assert_eq!(app.operation.field("window"), "Music: Track:Player:player");
        assert!(app.operation.field("pid").is_empty() && app.operation.field("executable").is_empty());
        app.action("op:action:list_sessions").unwrap();
        app.operation.last_response = sessions;
        app.action("op:audio-session:1").unwrap();
        assert_eq!(app.operation.action, "start");
        assert!(!app.operation.running);
        let request: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(request["pid"], 72);
        assert!(request.get("executable").is_none() && request.get("window").is_none());
        let tracks = serde_json::json!({"status":"recording","tracks":[
            {"status":"recording","label":"Music","pid":72,"format":"wav","bit_depth":32},
            {"status":"recording","label":"Speech","pid":314,"format":"aac","bitrate_kbps":256}
        ]});
        let lines = operation_result_lines("per_app_audio", Some(&tracks), "").unwrap().0;
        assert!(lines[0].contains("Music") && lines[0].contains("32-bit"));
        assert!(lines[1].contains("Speech") && lines[1].contains("256 kbps"));
        let stopped = serde_json::json!({"status":"stopped","tracks":[
            {"status":"stopped","label":"Music","pid":72,"format":"wav","frames":48000,
             "duration_seconds":1.0,"bytes":192044,"mute_held_by_other_track":true},
            {"status":"stopped","label":"Speech","pid":314,"format":"aac","frames":96000,
             "duration_seconds":2.0,"bytes":63800,"muted_speakers":true}
        ]});
        let lines = format_per_app_audio_lines(&stopped);
        assert_eq!(lines.iter().filter(|s| s.starts_with("Recording stopped")).count(), 2);
        assert!(lines.iter().any(|s| s.contains("Another recording")));
    }
    #[test]
    fn dvd_remote_panel_navigates_the_disc_and_recovers_after_a_refused_jump() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("disc-remote");
        let disc = crate::remote_disc::disc_fixture(&data.path);
        crate::engine_cli::settings_command(&[
            "--settings-set".into(), "dvd_remote.default_audio_language=fr".into(),
        ]).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        let disc_settings = app.settings_category_keys(4);
        for setting in ["dvd_remote", "dvd_remote.default_audio_language",
            "dvd_remote.default_subtitle_language", "dvd_remote.repeat_delay_ms",
            "dvd_remote.auto_skip_warnings", "dvd_remote.resume_last_position"] {
            assert!(disc_settings.iter().any(|row| row.key == setting), "{setting}");
        }
        app.action("operations_page").unwrap();
        app.action("op:kind:dvd_remote").unwrap();
        app.draw(&mut canvas);
        for key in ["inspect", "status", "press", "jump", "keymap", "frame", "window"] {
            assert!(app.hits.iter().any(|hit| hit.action == format!("op:action:{key}")));
        }
        assert!(app.hits.iter().any(|hit| hit.action == "op:pick:source"));
        assert!(app.hits.iter().any(|hit| hit.action == "op:remote-window"));
        app.action("op:field:source").unwrap();
        app.input(disc.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.contains("Title 1 of 2"), "{}", app.operation.result);
        // Live decoded picture preview directly in the Operations panel.
        app.action("op:menu-view").unwrap();
        assert!(app.operation.menu_open);
        let live_pic = app.operation.menu_frame.as_ref().expect("live decoded frame");
        assert_eq!((live_pic.width, live_pic.height), (64, 48));
        app.action("op:menu-close").unwrap();
        assert!(!app.operation.menu_open);
        app.action("op:action:press").unwrap();
        app.draw(&mut canvas);
        for button in crate::dvd_remote::BUTTONS {
            assert!(app.hits.iter().any(|hit| hit.action == format!("op:remote:{button}")));
        }
        app.action("op:field:default_audio_language").unwrap();
        app.input("en");
        assert!(!app.remote_key(40, false), "navigation must leave the editor alone");
        app.action("op:remote:enter").unwrap();
        wait_for_operation(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["current_audio"], 1);
        assert!(app.remote_key(34, false));
        wait_for_operation(&mut app, &mut canvas);
        assert!(app.operation.result.contains("00:01:00.060"), "{}", app.operation.result);
        app.operation.last_remote_key = Some((34, Instant::now()));
        assert!(app.remote_key(34, true));
        assert!(!app.operation.running);
        if let Some(dir) = std::env::var_os("DISC_TEST_RENDER") {
            let image = crate::snapshot_png::encode(1200, 750, canvas.data(), &[]);
            std::fs::write(PathBuf::from(dir).join("disc-remote.png"), image).unwrap();
        }
        // Native remote window driven directly by App::poll() -> Remote::poll().
        app.action("op:remote-window").unwrap();
        assert!(app.remote_window.is_some());
        app.remote_window.as_mut().unwrap().test_key(83);
        app.poll();
        assert_eq!(app.operation.last_response.as_ref().unwrap()["paused"], true);
        app.action("op:remote-window").unwrap();
        assert!(app.remote_window.is_none());
        app.action("op:action:jump").unwrap();
        app.action("op:field:chapter").unwrap();
        app.input("4");
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.contains("chapter 4 is not on title 1"));
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["current_chapter"], 2);
        app.action("op:action:keymap").unwrap();
        app.action("op:choice:keymap:apply").unwrap();
        app.action("op:field:alias").unwrap();
        app.input("confirm");
        app.operation.fields.insert("button".into(), "enter".into());
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.contains("confirm"), "{}", app.operation.result);
        app.action("op:choice:keymap:load").unwrap();
        let request: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(request, serde_json::json!({"action":"keymap","keymap":"load"}));
    }
    #[test]
    fn media_step_editor_pages_saves_and_reopens() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("media-step-editor");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:time_remap").unwrap();
        for _ in 0..14 { app.action("op:step").unwrap(); }
        app.action("op:steps-open").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:steps-page:1"));
        app.action("op:steps-page:1").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:step-select:10"));
        app.action("op:step-select:10").unwrap();
        app.action("op:step-remove").unwrap();
        assert_eq!(app.operation.steps.len(), 13);
        app.action("op:step-save").unwrap();
        let saved = crate::engine_cli::runtime_settings().unwrap().get_text("pipeline.steps").unwrap();
        assert_eq!(serde_json::from_str::<OperationValue>(&saved).unwrap().as_array().unwrap().len(), 13);
        let path = std::env::current_dir().unwrap().join("bloat/tmp/disc-library-media-steps.png");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, crate::snapshot_png::encode(1200, 750, canvas.data(), &[])).unwrap();
        let reopened = App::new(start(true));
        assert_eq!(reopened.operation.steps.len(), 13);
    }

    #[test]
    fn watch_actions_use_scoped_payloads() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("watch-controls");
        struct StopWatch;
        impl Drop for StopWatch {
            fn drop(&mut self) { let _ = crate::engine_cli::gui_operation("render_queue", r#"{"action":"watch_stop"}"#); }
        }
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let folder = std::env::current_dir().unwrap().join("bloat/tmp").join(format!("watch-controls-{stamp}"));
        std::fs::create_dir_all(&folder).unwrap();
        let folder_text = folder.to_string_lossy().into_owned();
        app.action("operations_page").unwrap();
        app.action("op:kind:render_queue").unwrap();
        app.action("op:action:watch_start").unwrap();
        app.action("op:field:directory").unwrap();
        app.input(&folder_text);
        let start: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(start["action"], "watch_start");
        assert_eq!(start["directory"], folder_text);
        let started = crate::engine_cli::gui_operation("render_queue", &start.to_string()).unwrap();
        let _watch_guard = StopWatch;
        assert_eq!(started["enabled"], true);
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:action:watch_stop"));
        app.action("op:action:watch_status").unwrap();
        let status: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(status, serde_json::json!({"action":"watch_status"}));
        let current = crate::engine_cli::gui_operation("render_queue", &status.to_string()).unwrap();
        assert_eq!(current["enabled"], true);
        assert_eq!(
            std::fs::canonicalize(current["directory"].as_str().unwrap()).unwrap(),
            std::fs::canonicalize(&folder).unwrap()
        );
        app.operation.last_response = Some(current);
        app.draw(&mut canvas);
        let path = std::env::current_dir().unwrap().join("bloat/tmp/disc-library-watch-controls.png");
        std::fs::write(&path, crate::snapshot_png::encode(1200, 750, canvas.data(), &[])).unwrap();
        app.action("op:action:watch_stop").unwrap();
        assert!(!app.operation.running);
        assert!(app.operation.last_response.is_none());
        app.draw(&mut canvas);
        assert_ne!(app.operation.action, "watch_status");
        let stop: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(stop, serde_json::json!({"action":"watch_stop"}));
        let stopped = crate::engine_cli::gui_operation("render_queue", &stop.to_string()).unwrap();
        assert_eq!(stopped["enabled"], false);
    }
    #[test]
    fn expanded_operation_fields_build_typed_payloads() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("expanded-operation-fields");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:keyframe_motion").unwrap();
        app.action("op:list:keyframes").unwrap();
        for (name, value) in [("frame","3"),("position_x","12.5"),("position_y","9"),("scale_x","1.2"),("scale_y","1"),("opacity","0.5"),("crop_x","2"),("crop_y","3"),("crop_width","100"),("crop_height","50")] {
            app.action(&format!("op:cell:{name}")).unwrap(); app.input(value);
        }
        app.action("op:row").unwrap(); app.action("op:row-close").unwrap();
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["keyframes"][0]["position"], serde_json::json!([12.5,9.0]));
        assert_eq!(payload["keyframes"][0]["scale"], serde_json::json!([1.2,1.0]));
        assert_eq!(payload["keyframes"][0]["crop"], serde_json::json!([2.0,3.0,100.0,50.0]));
        assert_eq!(payload["keyframes"][0]["opacity"], 0.5);
        app.action("op:kind:timeline_edl").unwrap();
        app.action("op:list:sources").unwrap();
        for (name, value) in [("reel","AX"),("path","/media/film.mp4")] { app.action(&format!("op:cell:{name}")).unwrap(); app.input(value); }
        app.action("op:row").unwrap(); app.action("op:row-close").unwrap();
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["sources"]["AX"], "/media/film.mp4");
        app.action("op:kind:media_organizer").unwrap();
        app.action("op:field:source_folder").unwrap(); app.input("/media/folder");
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["source_folder"], "/media/folder");
        app.action("op:kind:interchange_atoms").unwrap();
        app.action("op:field:timecode_hours").unwrap(); app.input("1");
        app.action("op:choice:timecode_rate:24").unwrap();
        app.action("op:field:track_name").unwrap(); app.input("Picture");
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["timecode"]["rate"], "24");
        assert_eq!(payload["timecode"]["hours"], 1);
        assert_eq!(payload["track_name"], "Picture");
        for flat_key in crate::net::INTERCHANGE_FLAT_TIMECODE_FIELDS {
            assert!(
                payload.get(*flat_key).is_none(),
                "GUI nested timecode payload must not include flat {flat_key}: {payload}"
            );
        }
        app.action("op:kind:motion_graphics").unwrap();
        app.action("op:list:layers").unwrap();
        for (name, value) in [("title","Caption"),("start_frame","2"),("end_frame","8"),("start_x","10"),("start_y","20"),("end_x","30"),("end_y","40"),("start_opacity","0.2"),("end_opacity","1")] {
            app.action(&format!("op:cell:{name}")).unwrap(); app.input(value);
        }
        app.action("op:row").unwrap(); app.action("op:row-close").unwrap();
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["layers"][0]["keyframes"][0]["position"], serde_json::json!([10.0,20.0]));
        assert_eq!(payload["layers"][0]["keyframes"][1]["frame"], 5);
        assert_eq!(payload["layers"][0]["keyframes"][1]["opacity"], 1.0);
        app.action("op:kind:hotkey_macros").unwrap();
        app.action("op:list:macros").unwrap();
        for (name, value) in [("name","Sequence"),("delay_ms","25"),("operation_kind","scene"),("scene","Main")] {
            app.action(&format!("op:cell:{name}")).unwrap(); app.input(value);
        }
        app.action("op:row").unwrap(); app.action("op:row-close").unwrap();
        app.action("op:field:stroke").unwrap(); app.input("Ctrl+M");
        app.action("op:field:name").unwrap(); app.input("Sequence");
        app.action("op:choice:shortcut:macro").unwrap();
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["bindings"]["Ctrl+M"]["kind"], "run_macro");
        assert_eq!(payload["macros"][0]["steps"][0]["operation"]["scene"], "Main");
    }
    #[test]
    fn streaming_shortcut_and_macro_rows_keep_endpoint() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("stream-shortcut-fields");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:hotkey_macros").unwrap();
        app.action("op:field:stroke").unwrap(); app.input("Ctrl+T");
        app.action("op:field:endpoint").unwrap(); app.input("srt://127.0.0.1:9000");
        app.action("op:choice:shortcut:stream").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:choice:shortcut:macro"));
        let shortcut: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(shortcut["bindings"]["Ctrl+T"]["kind"], "toggle_streaming");
        assert_eq!(shortcut["endpoint"], "srt://127.0.0.1:9000");
        app.action("op:list:macros").unwrap();
        for (field, value) in [("name", "Live"), ("operation_kind", "stream"), ("delay_ms", "25")] {
            app.action(&format!("op:cell:{field}")).unwrap(); app.input(value);
        }
        app.action("op:row").unwrap(); app.action("op:row-close").unwrap();
        let macro_payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(macro_payload["macros"][0]["steps"][0]["operation"]["kind"], "toggle_streaming");
        assert_eq!(macro_payload["endpoint"], "srt://127.0.0.1:9000");
    }
    #[test]
    fn restoration_toggles_start_at_effective_defaults_without_overrides() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("restoration-toggle-defaults");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:audio_restoration").unwrap();
        for key in ["de_click", "de_hum", "denoise", "de_esser", "leveler"] {
            assert!(app.operation.effective_bool(key), "{key}");
        }
        let before: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert!(before.get("de_click").is_none());
        app.action("op:toggle:de_click").unwrap();
        let after: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(after["de_click"], false);
        crate::engine_cli::settings_command(&["--settings-set".into(), "audio_restoration={\"de_click\":false}".into()]).unwrap();
        app.action("op:kind:audio_restoration").unwrap();
        assert!(!app.operation.effective_bool("de_click"));
        let configured: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert!(configured.get("de_click").is_none());
        app.action("op:toggle:de_click").unwrap();
        let changed: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert!(changed.get("de_click").is_none());
        assert!(!app.operation.effective_bool("de_click"));
        assert!(app.operation.result.contains("saved operation settings"));
    }
    #[test]
    fn preview_viewport_uses_live_settings_and_displays_the_rendered_pixels() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("viewport-panel");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        let red = data.path.join("red.ppm");
        let blue = data.path.join("blue.ppm");
        for (path, pixel) in [(&red, [255u8, 0, 0]), (&blue, [0, 0, 255])] {
            fs::write(path, [b"P6\n8 4\n255\n".to_vec(), pixel.repeat(32)].concat()).unwrap();
        }
        let category = app.settings_category_keys(3);
        for (key, value) in [
            ("preview_viewport.show_safe_guides", "false"),
            ("preview_viewport.default_fit_mode", "actual"),
            ("preview_viewport.zoom_step_percent", "10"),
            ("preview_viewport.split_compare_ratio", "0.25"),
            ("preview_viewport.checkerboard_alpha", "true"),
        ] {
            assert!(category.iter().any(|row| row.key == key), "{key}");
            app.apply_studio_json_setting(key, value).unwrap();
        }
        assert!(app.apply_studio_json_setting("preview_viewport", r#"{"source_b":"saved.ppm"}"#).is_err());
        app.action("operations_page").unwrap();
        app.action("op:kind:preview_viewport").unwrap();
        app.draw(&mut canvas);
        for action in ["inspect", "transform", "compare", "guides"] {
            assert!(app.hits.iter().any(|h| h.action == format!("op:action:{action}")));
        }
        assert!(app.hits.iter().any(|h| h.action == "op:choice:fit:fill"));
        assert!(!app.hits.iter().any(|h| h.action == "op:field:source_b"));
        let enter = |app: &mut App, field: &str, value: &str| {
            app.action(&format!("op:field:{field}")).unwrap();
            app.input(value);
        };
        enter(&mut app, "source", red.to_str().unwrap());
        enter(&mut app, "zoom_steps", "1");
        execute(&mut app, &mut canvas);
        let report = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(report["action"], "inspect");
        assert_eq!(report["framing"]["fit"], "actual");
        assert_eq!(report["framing"]["zoom"], 110.0);

        app.action("op:action:transform").unwrap();
        enter(&mut app, "width", "16");
        enter(&mut app, "height", "8");
        execute(&mut app, &mut canvas);
        assert!(app.operation.picture_open, "{}", app.operation.result);
        let frame = app.operation.picture_frame.as_ref().unwrap();
        assert_eq!((frame.width, frame.height), (16, 8));
        assert_eq!(&frame.pixels[..3], &[64; 3]);
        app.action("op:menu-close").unwrap();

        app.action("op:action:compare").unwrap();
        enter(&mut app, "source_a", red.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.contains("source_b"), "{}", app.operation.result);
        assert!(app.operation.picture_frame.is_none());
        enter(&mut app, "source_b", blue.to_str().unwrap());
        app.action("op:choice:compare_mode:wipe").unwrap();
        let payload: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        for hidden in ["width", "height", "zoom_steps", "source"] {
            assert!(payload.get(hidden).is_none(), "{payload}");
        }
        execute(&mut app, &mut canvas);
        let frame = app.operation.picture_frame.as_ref().expect(&app.operation.result);
        assert_eq!(&frame.pixels[..9], &[0, 0, 255, 0, 0, 255, 255, 0, 0]);
        assert_eq!(canvas.data()[300 * 1200 + 240] & 0xffffff, 0x0000ff);
        assert_eq!(canvas.data()[300 * 1200 + 780] & 0xffffff, 0xff0000);
        app.action("op:menu-close").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:menu-view"));
        let lines = viewport_lines(app.operation.last_response.as_ref().unwrap());
        assert!(lines.iter().any(|line| line.contains("MAE 170.000")));
        app.action("op:action:guides").unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.picture_frame.is_none());
        let report = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(report["guides"]["crosshair"]["x"], 8);
        assert!(viewport_lines(report).iter().any(|line| line.contains("4:3 matte")));
    }

    #[test]
    fn preview_view_is_wired_interactively_into_preview_and_operations_pages() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("preview-view-wired");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // 1. Page::Preview binds PreviewView transport, scrub, step and split controls live.
        app.page = Page::Preview;
        app.preview_view.set_picture(crate::preview_viewport::Picture {
            size: crate::preview_viewport::Size::new(320, 180),
            pixel_aspect: (1, 1),
            duration_ms: 1_000,
            cadence: crate::preview_viewport::Cadence::from_parts(24, 1),
        });
        let f0 = vec![0x0010_2030u32; 320 * 180];
        let f1 = vec![0x00a0_2010u32; 320 * 180];
        app.push_preview_frame(crate::preview_viewport::CachedPreviewFrame::new(
            Some(0),
            0,
            crate::preview_viewport::Size::new(320, 180),
            false,
            f0,
            None,
        ));
        app.push_preview_frame(crate::preview_viewport::CachedPreviewFrame::new(
            Some(1),
            42,
            crate::preview_viewport::Size::new(320, 180),
            false,
            f1,
            None,
        ));
        app.draw(&mut canvas);
        for hit_key in ["pv:step_back", "pv:step_forward", "pv:compare", "pv:scrub"] {
            assert!(
                app.hits.iter().any(|h| h.action == hit_key),
                "Page::Preview missing interactive PreviewView hit {hit_key}"
            );
        }
        let row = app.preview_view.row(&canvas);
        assert!(app.preview_pointer_press(&canvas, row.forward.x + 4, row.forward.y + 4));
        assert!(app.preview_pointer_release());
        assert_eq!(app.preview_view.transport.position.frame, 1);
        assert!(app.paused, "stepping pauses live playback");

        // Scrub by pointer press -> drag -> release.
        let mid_x = row.bar.x + row.bar.w / 2;
        assert!(app.preview_pointer_press(&canvas, mid_x, row.bar.y + 2));
        assert!(app.preview_view.transport.position.frame >= 10);
        assert!(app.preview_pointer_drag(&canvas, row.bar.x + 2, row.bar.y + 2));
        assert_eq!(app.preview_view.transport.position.frame, 0);
        assert!(app.preview_pointer_release());

        // Toggle comparison split and drag the divider handle.
        assert!(!app.preview_view.comparison.enabled);
        assert!(app.preview_pointer_press(&canvas, row.compare.x + 4, row.compare.y + 4));
        assert!(app.preview_pointer_release());
        assert!(app.preview_view.comparison.enabled);
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "pv:split"));
        let placed = app.preview_view.place(&canvas);
        let handle = app.preview_view.comparison.handle(placed.rect);
        assert!(app.preview_pointer_press(&canvas, handle.x + 2, handle.y + 2));
        assert!(app.preview_pointer_drag(&canvas, placed.rect.x + placed.rect.w / 4, handle.y + 2));
        assert!((app.preview_view.comparison.divider - 0.25).abs() < 0.03);
        assert!(app.preview_pointer_release());

        // 2. Page::Operations routes preview_viewport compare output through PreviewView too.
        let red = data.path.join("before.ppm");
        let blue = data.path.join("after.ppm");
        fs::write(&red, [b"P6\n16 8\n255\n".to_vec(), [255u8, 0, 0].repeat(128)].concat()).unwrap();
        fs::write(&blue, [b"P6\n16 8\n255\n".to_vec(), [0u8, 0, 255].repeat(128)].concat()).unwrap();
        app.action("operations_page").unwrap();
        app.action("op:kind:preview_viewport").unwrap();
        app.action("op:action:compare").unwrap();
        app.action("op:field:source_a").unwrap();
        app.input(red.to_str().unwrap());
        app.action("op:field:source_b").unwrap();
        app.input(blue.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(app.operation.picture_open);
        assert!(app.hits.iter().any(|h| h.action == "pv:compare"));
        let ops_row = app.operation.preview_view.row(&canvas);
        assert!(app.preview_pointer_press(&canvas, ops_row.compare.x + 4, ops_row.compare.y + 4));
        assert!(app.preview_pointer_release());
        assert!(app.operation.preview_view.comparison.enabled);
    }

    fn write_solid_prores_quicktime_mkv(
        path: &std::path::Path,
        width: u32,
        height: u32,
        fps: (u32, u32),
        frame_colors: &[[u8; 3]],
    ) {
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingAudioCodec, RecordingContainer,
            RecordingVideoCodec,
        };
        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Matroska,
            width as usize,
            height as usize,
            fps,
            20_000,
            None,
        );
        opts.video_codec = RecordingVideoCodec::parse("prores_hq").unwrap();
        opts.audio_codec = RecordingAudioCodec::Pcm;
        let mut sink = ContainerMediaSink::create(path, opts).unwrap();
        for &[r, g, b] in frame_colors {
            let mut bgra = Vec::with_capacity((width * height * 4) as usize);
            for _ in 0..(width * height) {
                bgra.extend_from_slice(&[b, g, r, 255]);
            }
            sink.push_bgra(&bgra).unwrap();
        }
        sink.finish().unwrap();
    }

    fn dominant_rgb(xrgb: u32) -> (u8, u8, u8) {
        (((xrgb >> 16) & 0xff) as u8, ((xrgb >> 8) & 0xff) as u8, (xrgb & 0xff) as u8)
    }

    #[test]
    fn operations_stepping_and_scrubbing_reapply_transform_guides_and_advance_both_compare_sources() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("ops-step-reapply");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        let clip_a = data.path.join("clip_a.mkv");
        let clip_b = data.path.join("clip_b.mkv");
        // Frame 0..3 with distinct colors so every step is unmistakably measurable in real pixels.
        write_solid_prores_quicktime_mkv(
            &clip_a,
            64,
            32,
            (24, 1),
            &[[220, 20, 20], [20, 220, 20], [20, 20, 220], [220, 220, 20]],
        );
        write_solid_prores_quicktime_mkv(
            &clip_b,
            64,
            32,
            (24, 1),
            &[[20, 220, 220], [220, 20, 220], [230, 230, 230], [20, 20, 20]],
        );

        // 1. Transform with resize (64x32 -> 32x16) and safe guides enabled: stepping & scrubbing
        //    must keep transformed dimensions and drawn guides, never reverting to raw 64x32 source.
        app.apply_studio_json_setting("preview_viewport.show_safe_guides", "true")
            .unwrap();
        app.action("operations_page").unwrap();
        app.action("op:kind:preview_viewport").unwrap();
        app.action("op:action:transform").unwrap();
        app.action("op:field:source").unwrap();
        app.input(clip_a.to_str().unwrap());
        app.action("op:field:width").unwrap();
        app.input("32");
        app.action("op:field:height").unwrap();
        app.input("16");
        execute(&mut app, &mut canvas);
        assert!(app.operation.picture_open, "{}", app.operation.result);

        let check_transformed_frame = |app: &App, expected_dom: char, label: &str| {
            let pf = app.operation.picture_frame.as_ref().expect(label);
            assert_eq!((pf.width, pf.height), (32, 16), "{label}: must preserve transformed 32x16 size");
            let rendered = app.operation.preview_rendered.as_ref().expect(label);
            assert_eq!(rendered.len(), 32 * 16, "{label}: rendered xrgb must stay 32x16");
            // Safe guides: title-safe outline draws pure yellow (0x00FFFF00) and action-safe white (0x00FFFFFF).
            assert!(
                rendered.contains(&0x00FF_FF00) && rendered.contains(&0x00FF_FFFF),
                "{label}: safe guides must stay drawn after stepping/scrubbing"
            );
            let center = dominant_rgb(rendered[8 * 32 + 16]);
            match expected_dom {
                'r' => assert!(
                    center.0 >= 40 && center.0 > center.1.saturating_mul(4) && center.0 > center.2.saturating_mul(4),
                    "{label}: expected tone-mapped red, got {center:?}"
                ),
                'g' => assert!(
                    center.1 >= 40 && center.1 > center.0.saturating_mul(4) && center.1 > center.2.saturating_mul(4),
                    "{label}: expected tone-mapped green, got {center:?}"
                ),
                'b' => assert!(
                    center.2 >= 30 && center.2 < 120 && center.2 > center.0.saturating_mul(4) && center.2 > center.1.saturating_mul(4),
                    "{label}: expected tone-mapped blue (proving color management stayed applied), got {center:?}"
                ),
                _ => {}
            }
        };

        check_transformed_frame(&app, 'r', "transform initial frame 0");

        // Step forward to frame 1 via keyboard/button command.
        assert!(app.preview_view_command("pv:step_forward"));
        assert_eq!(app.operation.preview_view.transport.position.frame, 1);
        check_transformed_frame(&app, 'g', "transform stepped frame 1");

        // Step forward to frame 2 via pointer press on StepForward control.
        app.draw(&mut canvas);
        let row = app.operation.preview_view.row(&canvas);
        assert!(app.preview_pointer_press(&canvas, row.forward.x + 4, row.forward.y + 4));
        assert!(app.preview_pointer_release());
        assert_eq!(app.operation.preview_view.transport.position.frame, 2);
        check_transformed_frame(&app, 'b', "transform pointer-stepped frame 2");

        // Scrub back to frame 0 via scrub bar.
        assert!(app.preview_pointer_press(&canvas, row.bar.x + 1, row.bar.y + 2));
        assert!(app.preview_pointer_release());
        assert_eq!(app.operation.preview_view.transport.position.frame, 0);
        check_transformed_frame(&app, 'r', "transform scrubbed back to frame 0");
        app.action("op:menu-close").unwrap();

        // 2. Compare two multi-frame videos: stepping must advance BOTH source_a and source_b
        //    and update preview_before, preview_after, and composed preview_rendered.
        app.apply_studio_json_setting("preview_viewport.show_safe_guides", "false")
            .unwrap();
        app.apply_studio_json_setting("preview_viewport.tone_map", "none")
            .unwrap();
        app.action("op:action:compare").unwrap();
        app.action("op:field:source_a").unwrap();
        app.input(clip_a.to_str().unwrap());
        app.action("op:field:source_b").unwrap();
        app.input(clip_b.to_str().unwrap());
        app.action("op:choice:compare_mode:split").unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.picture_open, "{}", app.operation.result);

        // Frame 0: left = Red (clip_a[0]), right = Cyan (clip_b[0]).
        {
            let before = app.operation.preview_before.as_ref().unwrap();
            let after = app.operation.preview_after.as_ref().unwrap();
            let rendered = app.operation.preview_rendered.as_ref().unwrap();
            let b0 = dominant_rgb(before[16 * 64 + 16]);
            let a0 = dominant_rgb(after[16 * 64 + 48]);
            let rl = dominant_rgb(rendered[16 * 64 + 16]);
            let rr = dominant_rgb(rendered[16 * 64 + 48]);
            assert!(b0.0 > 120 && b0.1 < 80, "frame 0 before should be red, got {b0:?}");
            assert!(a0.1 > 120 && a0.2 > 120 && a0.0 < 80, "frame 0 after should be cyan, got {a0:?}");
            assert!(rl.0 > 120 && rl.1 < 80, "frame 0 left should be red, got {rl:?}");
            assert!(rr.1 > 120 && rr.2 > 120 && rr.0 < 80, "frame 0 right should be cyan, got {rr:?}");
        }

        // Step forward to frame 1: BOTH sources must advance -> left = Green (clip_a[1]), right = Magenta (clip_b[1]).
        assert!(app.preview_view_command("pv:step_forward"));
        assert_eq!(app.operation.preview_view.transport.position.frame, 1);
        {
            let before = app.operation.preview_before.as_ref().unwrap();
            let after = app.operation.preview_after.as_ref().unwrap();
            let rendered = app.operation.preview_rendered.as_ref().unwrap();
            let b1 = dominant_rgb(before[16 * 64 + 16]);
            let a1 = dominant_rgb(after[16 * 64 + 48]);
            let rl = dominant_rgb(rendered[16 * 64 + 16]);
            let rr = dominant_rgb(rendered[16 * 64 + 48]);
            assert!(b1.1 > 120 && b1.0 < 80, "frame 1 before must advance to green, got {b1:?}");
            assert!(a1.0 > 120 && a1.2 > 120 && a1.1 < 80, "frame 1 after must advance to magenta, got {a1:?}");
            assert!(rl.1 > 120 && rl.0 < 80, "frame 1 left must advance to green, got {rl:?}");
            assert!(rr.0 > 120 && rr.2 > 120 && rr.1 < 80, "frame 1 right must advance to magenta, got {rr:?}");
        }

        // Step forward to frame 2: left = Blue (clip_a[2]), right = White (clip_b[2]).
        assert!(app.preview_view_command("pv:step_forward"));
        assert_eq!(app.operation.preview_view.transport.position.frame, 2);
        {
            let after = app.operation.preview_after.as_ref().unwrap();
            let rendered = app.operation.preview_rendered.as_ref().unwrap();
            let a2 = dominant_rgb(after[16 * 64 + 48]);
            let rl = dominant_rgb(rendered[16 * 64 + 16]);
            let rr = dominant_rgb(rendered[16 * 64 + 48]);
            assert!(a2.0 > 150 && a2.1 > 150 && a2.2 > 150, "frame 2 after must advance to white, got {a2:?}");
            assert!(rl.2 > 120 && rl.0 < 80, "frame 2 left must advance to blue, got {rl:?}");
            assert!(rr.0 > 150 && rr.1 > 150 && rr.2 > 150, "frame 2 right must advance to white, got {rr:?}");
        }
    }

    #[test]
    fn preview_exact_stepping_at_high_fps_and_runtime_configurable_cache_and_radio_settings() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("preview-high-fps-cache");
        let prev_budget = crate::memory_budget::shared_config();
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig::new(
            crate::memory_budget::ResourceMode::Standard,
        ));
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // 1. Exact frame stepping at 60 fps (16.67 ms/frame < 20 ms) and 120 fps (8.33 ms/frame).
        for (fps_num, file_name) in [(60u32, "step_60fps.mkv"), (120u32, "step_120fps.mkv")] {
            let clip = data.path.join(file_name);
            write_solid_prores_quicktime_mkv(
                &clip,
                64,
                32,
                (fps_num, 1),
                &[[220, 20, 20], [20, 220, 20], [20, 20, 220], [220, 220, 20]],
            );
            app.page = Page::Preview;
            app.preview_source = Some(clip);
            app.preview_frames.clear();
            app.preview_current = None;
            let cadence = crate::preview_viewport::Cadence::from_parts(fps_num, 1);
            app.preview_view.set_picture(crate::preview_viewport::Picture {
                size: crate::preview_viewport::Size::new(64, 32),
                pixel_aspect: (1, 1),
                duration_ms: cadence.time_at(4),
                cadence,
            });
            app.sync_preview_frame_to_transport();

            let sample_canvas_center = |app: &mut App, canvas: &mut Canvas| -> (u8, u8, u8) {
                app.draw(canvas);
                let placed = app.preview_view.place(canvas);
                let cx = (placed.device.x + placed.device.w / 2) as usize;
                let cy = (placed.device.y + placed.device.h / 2) as usize;
                let stride = canvas.w as usize;
                dominant_rgb(canvas.data()[cy * stride + cx])
            };

            let c0 = sample_canvas_center(&mut app, &mut canvas);
            assert!(c0.0 > 150 && c0.1 < 80, "{fps_num}fps frame 0 must draw red, got {c0:?}");

            assert!(app.preview_view_command("pv:step_forward"));
            assert_eq!(app.preview_view.transport.position.frame, 1);
            let c1 = sample_canvas_center(&mut app, &mut canvas);
            assert!(c1.1 > 150 && c1.0 < 80, "{fps_num}fps frame 1 must draw green (not stuck on frame 0), got {c1:?}");

            assert!(app.preview_view_command("pv:step_forward"));
            assert_eq!(app.preview_view.transport.position.frame, 2);
            let c2 = sample_canvas_center(&mut app, &mut canvas);
            assert!(c2.2 > 150 && c2.0 < 80, "{fps_num}fps frame 2 must draw blue, got {c2:?}");

            assert!(app.preview_view_command("pv:step_forward"));
            assert_eq!(app.preview_view.transport.position.frame, 3);
            let c3 = sample_canvas_center(&mut app, &mut canvas);
            assert!(c3.0 > 150 && c3.1 > 150 && c3.2 < 80, "{fps_num}fps frame 3 must draw yellow, got {c3:?}");
        }

        // 2. Preview cache settings are configurable in Settings UI (Tab 3 NLE & Color),
        //    enforce retained bytes in Standard mode, and lift the 240-frame cap in YOLO.
        let nle_settings = app.settings_category_keys(3);
        assert!(nle_settings.iter().any(|r| r.key == "preview_viewport.cache_max_frames"));
        assert!(nle_settings.iter().any(|r| r.key == "preview_viewport.cache_max_bytes"));
        assert!(nle_settings.iter().any(|r| r.key == "preview_viewport.decode_chunk_bytes"));
        app.apply_studio_json_setting("preview_viewport.decode_chunk_bytes", "524288")
            .unwrap();
        assert_eq!(
            disc_library::preview_media_io::preview_decode_chunk_bytes(),
            524_288,
            "Settings UI must update runtime preview decode chunk size immediately"
        );
        app.apply_studio_json_setting("preview_viewport.decode_chunk_bytes", "262144")
            .unwrap();
        app.preview_frames.clear();
        app.apply_studio_json_setting("preview_viewport.cache_max_frames", "0")
            .unwrap();
        // Each 64x32 XRGB frame = 8192 bytes; set byte budget to 16384 (2 frames).
        app.apply_studio_json_setting("preview_viewport.cache_max_bytes", "16384")
            .unwrap();
        for idx in 0..5u64 {
            app.push_preview_frame(crate::preview_viewport::CachedPreviewFrame::new(
                Some(idx),
                idx as i64 * 17,
                crate::preview_viewport::Size::new(64, 32),
                false,
                vec![idx as u32; 64 * 32],
                None,
            ));
        }
        assert_eq!(app.preview_frames.len(), 2);
        assert_eq!(app.preview_frames.retained_bytes(), 16_384);

        // Switch to YOLO via Settings UI: 240-frame and byte caps are lifted.
        app.apply_studio_json_setting("preview_viewport.cache_max_frames", "240")
            .unwrap();
        app.apply_studio_json_setting("memory_budget.mode", "yolo")
            .unwrap();
        app.preview_frames.clear();
        for idx in 0..255u64 {
            app.push_preview_frame(crate::preview_viewport::CachedPreviewFrame::new(
                Some(idx),
                idx as i64 * 8,
                crate::preview_viewport::Size::new(4, 4),
                false,
                vec![idx as u32; 16],
                None,
            ));
        }
        assert_eq!(
            app.preview_frames.len(),
            255,
            "YOLO mode must retain >240 frames without fixed ring eviction"
        );

        // 3. Radio concurrency setting is exposed in Settings UI (Tab 1 Broadcast & Output),
        //    configurable above 100 in Standard/Performance without clamping, and uncapped in YOLO.
        let broadcast_settings = app.settings_category_keys(1);
        assert!(broadcast_settings.iter().any(|r| r.key == "radio.max_parallel_stations"));
        assert_eq!(crate::radio_recorder::effective_max_concurrent_stations_opt(None), None);
        app.apply_studio_json_setting("memory_budget.mode", "standard")
            .unwrap();
        app.apply_studio_json_setting("radio.max_parallel_stations", "175")
            .unwrap();
        assert_eq!(
            crate::radio_recorder::effective_max_concurrent_stations_opt(None),
            Some(175)
        );
        assert_eq!(
            crate::radio_recorder::effective_max_concurrent_stations(Some(260)),
            260
        );

        // 4. UI preview frame push moves without transient cloning and sync_preview_frame_to_transport
        //    accounts for live decoded + XRGB buffers under Standard ceilings while keeping YOLO uncapped.
        app.preview_frames.clear();
        app.preview_current = None;
        app.apply_studio_json_setting("preview_viewport.cache_max_frames", "0")
            .unwrap();
        app.apply_studio_json_setting("preview_viewport.cache_max_bytes", "0")
            .unwrap();
        let move_buf = vec![0x00AA_BBCCu32; 64 * 32]; // 8,192 bytes
        let move_ptr = move_buf.as_ptr();
        app.push_preview_frame(crate::preview_viewport::CachedPreviewFrame::new(
            Some(42),
            420,
            crate::preview_viewport::Size::new(64, 32),
            false,
            move_buf,
            None,
        ));
        assert_eq!(app.preview_frames.len(), 1);
        assert_eq!(
            app.preview_frames.entries()[0].before.as_ptr(),
            move_ptr,
            "push_preview_frame must move entry into cache without a transient clone"
        );

        // Real 64x32 PPM: FrameData = 64*32*11 = 22,528 bytes; XRGB = 8,192 bytes; live peak = 30,720 bytes.
        let ppm_path = data.path.join("ui_budget_test.ppm");
        {
            let mut bytes = b"P6\n64 32\n255\n".to_vec();
            for _ in 0..(64 * 32) {
                bytes.extend_from_slice(&[20, 180, 40]);
            }
            std::fs::write(&ppm_path, bytes).unwrap();
        }
        app.preview_source = Some(ppm_path.clone());
        app.preview_view.set_picture(crate::preview_viewport::Picture {
            size: crate::preview_viewport::Size::new(64, 32),
            pixel_aspect: (1, 1),
            duration_ms: 42,
            cadence: crate::preview_viewport::Cadence::from_parts(24, 1),
        });
        app.preview_frames.clear();
        app.preview_current = None;
        // Standard ceiling = 24,000 bytes: fits decoded FrameData (22,528), but NOT decoded + XRGB (30,720)!
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(24_000),
            reserve: None,
        });
        app.sync_preview_frame_to_transport();
        assert!(
            app.preview_frames.is_empty() && app.preview_current.is_none(),
            "UI transport sync must not exceed Standard budget during XRGB conversion"
        );

        // Settings UI must reject decode_chunk_bytes in 1..=5 and step cleanly between 0 and >=6.
        for bad in ["1", "2", "3", "4", "5"] {
            assert!(
                app.apply_studio_json_setting("preview_viewport.decode_chunk_bytes", bad)
                    .is_err(),
                "Settings UI must reject decode_chunk_bytes={bad}"
            );
        }
        app.apply_studio_json_setting("preview_viewport.decode_chunk_bytes", "0")
            .unwrap();
        app.action("cfg:inc:preview_viewport.decode_chunk_bytes")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_int("preview_viewport.decode_chunk_bytes")
                .unwrap(),
            6
        );
        app.action("cfg:dec:preview_viewport.decode_chunk_bytes")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_int("preview_viewport.decode_chunk_bytes")
                .unwrap(),
            0
        );
        app.apply_studio_json_setting("preview_viewport.decode_chunk_bytes", "262144")
            .unwrap();

        // Standard ceiling = 32,000 bytes: fits decoded + XRGB (30,720) -> succeeds and caches frame
        // with an active RAII lease in the shared R16 ledger.
        let base_reserved = crate::memory_budget::shared_reserved_host_bytes();
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(base_reserved + 32_000),
            reserve: None,
        });
        app.sync_preview_frame_to_transport();
        assert_eq!(app.preview_frames.len(), 1);
        assert_eq!(app.preview_frames.retained_bytes(), 8_192);
        assert_eq!(app.preview_frames.leased_bytes(), 8_192);
        assert!(
            crate::memory_budget::shared_reserved_host_bytes() >= base_reserved + 8_192,
            "cached XRGB frame must hold its live RAII lease while retained in PreviewFrameCache"
        );
        app.preview_frames.clear();
        assert!(
            crate::memory_budget::shared_reserved_host_bytes() <= base_reserved,
            "clearing PreviewFrameCache must release cached XRGB RAII leases immediately"
        );

        // Operations-page scrubbing must surface operation_with_views errors as a scoped error
        // and clear the previous frame instead of leaving stale pixels visible.
        let op_scrub_src = data.path.join("ops_scrub_err.ppm");
        std::fs::copy(&ppm_path, &op_scrub_src).unwrap();
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Standard,
            ceiling: crate::memory_budget::Ceiling::Bytes(base_reserved + 2_000_000),
            reserve: None,
        });
        app.action("operations_page").unwrap();
        app.action("op:kind:preview_viewport").unwrap();
        app.operation.picture_open = true;
        app.operation.preview_source = Some(op_scrub_src.clone());
        app.operation.preview_request = Some(serde_json::json!({
            "action": "transform",
            "source": op_scrub_src.to_string_lossy(),
            "width": 64,
            "height": 32,
            "fit": "fit",
            "show_safe_guides": false
        }));
        app.operation.preview_frame_counts = (3, 3);
        app.operation.preview_view.set_picture(crate::preview_viewport::Picture {
            size: crate::preview_viewport::Size::new(64, 32),
            pixel_aspect: (1, 1),
            duration_ms: 125,
            cadence: crate::preview_viewport::Cadence::from_parts(24, 1),
        });
        app.sync_operation_preview_frame();
        assert!(
            app.operation.preview_rendered.is_some(),
            "initial Operations preview frame must load cleanly"
        );
        assert!(app.operation.preview_view.message.is_empty());
        let op_display_bytes = app
            .operation
            .preview_rendered
            .as_ref()
            .unwrap()
            .leased_bytes();
        assert_eq!(op_display_bytes, 8_192);
        assert!(
            crate::memory_budget::shared_reserved_host_bytes()
                >= base_reserved + op_display_bytes as u64,
            "Operations display XRGB buffer must keep its RAII lease alive while displayed"
        );

        // Induce a real operation_with_views error (missing source file) while scrubbing forward:
        // the stale frame must be cleared and a scoped error shown while controls remain usable.
        let backup_src = data.path.join("ops_scrub_err.ppm.bak");
        std::fs::rename(&op_scrub_src, &backup_src).unwrap();
        app.draw(&mut canvas);
        assert!(app.preview_view_command("pv:step_forward"));
        assert!(
            app.operation.preview_rendered.is_none(),
            "failed Operations scrub must clear the previous frame instead of leaving it visible"
        );
        assert!(app.operation.preview_before.is_none());
        assert!(app.operation.preview_after.is_none());
        assert!(app.operation.picture_frame.is_none());
        assert!(
            !app.operation.preview_view.message.is_empty(),
            "failed Operations scrub must show a scoped error message in the viewport"
        );
        assert!(app.operation.result.starts_with("Error:"));
        assert!(app.operation.preview_meta.starts_with("Error:"));
        assert!(app.operation.picture_open);
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "pv:step_back"),
            "viewport transport controls must stay interactive after a scoped scrub error"
        );

        // Restore source and scrub back: scoped recovery must succeed cleanly.
        std::fs::rename(&backup_src, &op_scrub_src).unwrap();
        assert!(app.preview_view_command("pv:step_back"));
        assert!(
            app.operation.preview_rendered.is_some(),
            "Operations viewport must recover cleanly once the scoped error is cleared"
        );
        assert!(app.operation.preview_view.message.is_empty());
        app.operation.picture_frame = None;
        app.operation.preview_before = None;
        app.operation.preview_after = None;
        app.operation.preview_rendered = None;

        // YOLO mode with tiny 1,024-byte ceiling still decodes & caches uncapped.
        app.action("preview_page").unwrap();
        app.preview_frames.clear();
        app.preview_current = None;
        crate::memory_budget::apply_shared_config(crate::memory_budget::BudgetConfig {
            mode: crate::memory_budget::ResourceMode::Yolo,
            ceiling: crate::memory_budget::Ceiling::Bytes(1_024),
            reserve: None,
        });
        app.sync_preview_frame_to_transport();
        assert_eq!(app.preview_frames.len(), 1);

        crate::memory_budget::apply_shared_config(prev_budget);
    }

    #[test]
    fn typed_operations_share_the_catalog_and_compose_media_steps() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("typed-operations");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        for &(name, _, _) in crate::settings_registry::OPERATIONS {
            assert!(operation_names().contains(&name), "{name}");
            app.action(&format!("op:kind:{name}")).unwrap();
            app.draw(&mut canvas);
            assert!(app.hits.iter().any(|h| h.action == "op:execute"), "{name}");
            assert!(!app.hits.iter().any(|h| h.action == "op:field:extra"));
        }
        app.action("op:kind:time_remap").unwrap();
        app.action("op:list:speed_points").unwrap();
        for (time, speed) in [("0", "1"), ("1", "0.5")] {
            for (key, value) in [("at_seconds", time), ("speed", speed)] {
                app.action(&format!("op:cell:{key}")).unwrap();
                app.input(value);
            }
            app.action("op:row").unwrap();
        }
        app.action("op:row-close").unwrap();
        app.action("op:field:refinements").unwrap();
        app.input("12");
        app.action("op:step").unwrap();
        app.action("op:kind:render_queue").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["steps"][0]["refinements"], 12);
        assert_eq!(payload["steps"][0]["speed_points"][1]["speed"], 0.5);
        app.action("op:kind:hotkey_macros").unwrap();
        app.action("op:choice:shortcut:scene").unwrap();
        app.action("op:field:stroke").unwrap();
        app.input("Ctrl+S");
        app.action("op:field:scene").unwrap();
        app.input("Stage");
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["bindings"]["Ctrl+S"]["scene"], "Stage");
    }

    #[test]
    fn time_remap_panel_uses_live_defaults_and_explicit_edits() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("remap-panel");
        let source = data.path.join("original.m2v");
        let output = data.path.join("retimed.mp4");
        fs::write(&source, generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64, height: 32, aspect: VideoAspect::Ratio4x3, frame_count: 8,
            telecined: false, letterboxed: false, luma_level: 100,
        })).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        app.action("cfg:open_nle").unwrap();
        let items = app.settings_category_keys(3);
        for field in [
            "speed",
            "interpolation",
            "refinements",
            "search_radius",
            "window_radius",
            "target_fps",
            "audio_sync_offset_ms",
            "audio_sync_max_offset_ms",
            "audio_resync_horizon_ms",
        ] {
            assert!(items.iter().any(|row| row.key == format!("time_remap.{field}")));
        }
        for action in [
            r#"cfg:set:time_remap:{"speed":2,"interpolation":"motion","refinements":6}"#,
            "cfg:set:time_remap.refinements:8", "cfg:set:time_remap.search_radius:7",
            "cfg:set:time_remap.target_fps:2400", "cfg:set:time_remap.target_fps:",
            "cfg:set:time_remap.audio_sync_offset_ms:65000", "cfg:set:time_remap.audio_sync_offset_ms:0",
            "cfg:set:time_remap.audio_sync_max_offset_ms:90000", "cfg:set:time_remap.audio_sync_max_offset_ms:0",
            "cfg:set:time_remap.audio_resync_horizon_ms:12000", "cfg:set:time_remap.audio_resync_horizon_ms:5000",
        ] {
            app.action(action).unwrap();
        }
        let settings = data.path.join("studio.json");
        let saved = fs::read(&settings).unwrap();
        for action in [
            r#"cfg:set:time_remap:{"source":"redirect.mp4"}"#,
            "cfg:set:time_remap.speed:0", "cfg:set:time_remap.interpolation:invalid",
            "cfg:set:time_remap.refinements:4294967296",
        ] {
            assert!(app.action(action).is_err());
            assert_eq!(fs::read(&settings).unwrap(), saved);
        }
        app.action("operations_page").unwrap();
        app.action("op:kind:time_remap").unwrap();
        app.draw(&mut canvas);
        for action in ["op:field:speed", "op:list:speed_points", "op:field:refinements",
            "op:field:search_radius", "op:field:window_radius", "op:field:bitrate_kbps",
            "op:choice:interpolation:motion", "op:choice:interpolation:blend", "op:execute"] {
            assert!(app.hits.iter().any(|hit| hit.action == action), "{action}");
        }
        assert_eq!(app.operation.remap_defaults["refinements"], 8);
        assert_eq!(app.operation.remap_defaults["search_radius"], 7);
        assert!(app.operation.remap_defaults.get("window_radius").is_none());
        for (key, value) in [
            ("source", source.to_str().unwrap()), ("output", output.to_str().unwrap()),
            ("speed", "1.5"), ("refinements", "2"), ("bitrate_kbps", "600"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        app.action("op:choice:interpolation:blend").unwrap();
        let request = app.operation.payload().unwrap();
        let resolved = crate::engine_cli::operation_input("time_remap", &request, true).unwrap();
        assert_eq!(resolved["speed"], 1.5);
        assert_eq!(resolved["refinements"], 2);
        assert_eq!(resolved["interpolation"], "blend");
        assert_eq!(resolved["bitrate_kbps"], 600);
        execute(&mut app, &mut canvas);
        let result = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(result["video_frames"], 12);
        assert_eq!(crate::footage::read(&output).unwrap().frames.len(), 12);
        let lines = operation_result_lines("time_remap", Some(result), "").unwrap().0;
        assert!(lines.iter().any(|line| line.contains("12 video frames")));
        assert!(app.hits.iter().any(|hit| hit.action == "op:preview"));
        if let Some(path) = std::env::var_os("DISC_REMAP_PANEL_SNAPSHOT") {
            fs::write(path, crate::snapshot_png::encode(1440, 900, canvas.data(), &[])).unwrap();
        }
        app.action("op:preview").unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.viewport.stats().published == 0 {
            app.poll();
            assert!(app.prev_error.is_empty() && Instant::now() < deadline,
                "Retimed preview failed {}", app.prev_error);
            thread::sleep(Duration::from_millis(5));
        }
        app.action("close").unwrap();
        assert!(app.page == Page::Operations);

        let before = fs::read(&output).unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.result.contains("new path"), "{}", app.operation.result);
        assert!(app.operation.last_response.is_none());
        assert!(app.operation.preview.is_none());
        assert_eq!(fs::read(&output).unwrap(), before);
        app.action("op:list:speed_points").unwrap();
        app.action("op:cell:at_seconds").unwrap();
        app.input("0");
        assert!(app.action("op:row").is_err());
        app.action("op:cell:speed").unwrap();
        app.input("0.5");
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        app.operation.output = data.path.join("curve.mp4").to_string_lossy().into_owned();
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().expect(&app.operation.result)["video_frames"], 4);
        let steps = serde_json::json!([{"operation":"time_remap","speed":0.5}]);
        let delivered = crate::unified_pipeline::studio(&source, &data.path.join("studio.mp4"), &steps).unwrap();
        assert_eq!(delivered["steps"][0]["frames"], 4);
        assert_eq!(delivered["frames"], 4);

        // Pages 1-3 expose curve, resync, container/codec/rate-control, precision,
        // and accelerator controls without scrolling, and build valid payloads.
        app.action("op:kind:time_remap").unwrap();
        app.action("op:fields:1").unwrap();
        app.draw(&mut canvas);
        for hit in [
            "op:choice:direction:reverse",
            "op:list:segments",
            "op:choice:audio_mode:wsola",
            "op:choice:audio_resync:auto",
            "op:field:audio_sync_offset_ms",
            "op:field:target_fps",
            "op:toggle:cfr",
        ] {
            assert!(app.hits.iter().any(|h| h.action == hit), "Page 1 missing {hit}");
        }
        app.action("op:choice:direction:reverse").unwrap();
        app.action("op:choice:audio_mode:wsola").unwrap();
        app.action("op:fields:2").unwrap();
        app.draw(&mut canvas);
        for hit in [
            "op:field:max_bitrate_kbps",
            "op:field:qp",
            "op:field:crf",
            "op:field:passes",
        ] {
            assert!(app.hits.iter().any(|h| h.action == hit), "Page 2 missing {hit}");
        }
        app.action("op:fields:3").unwrap();
        app.draw(&mut canvas);
        for hit in [
            "op:toggle:preserve_alpha",
            "op:field:audio_bitrate_kbps",
            "op:field:audio_bit_depth",
            "op:field:audio_sync_max_offset_ms",
            "op:field:audio_resync_horizon_ms",
        ] {
            assert!(app.hits.iter().any(|h| h.action == hit), "Page 3 missing {hit}");
        }
        app.action("op:field:audio_sync_max_offset_ms").unwrap();
        app.input("90000");
        app.action("op:field:audio_resync_horizon_ms").unwrap();
        app.input("12000");
        let payload = app.operation.payload().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&payload).unwrap();
        assert_eq!(parsed["direction"], "reverse");
        assert_eq!(parsed["audio_mode"], "wsola");
        assert_eq!(parsed["audio_sync_max_offset_ms"], 90000);
        assert_eq!(parsed["audio_resync_horizon_ms"], 12000);
    }

    #[test]
    fn time_remap_gui_exposes_and_executes_bezier_handles_for_speed_points_and_segments() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("remap-bezier-gui");
        let source = data.path.join("source.m2v");
        fs::write(
            &source,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 8,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            }),
        )
        .unwrap();

        // Verify operations widget declaration digest and list columns for both lists.
        let widget_raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
        let widget_doc: OperationValue = serde_json::from_str(widget_raw).unwrap();
        let declared_digest = widget_doc["content_digest"].as_str().unwrap().to_owned();
        let mut canonical = widget_doc.clone();
        canonical.as_object_mut().unwrap().remove("content_digest");
        let canonical_json = serde_json::to_string(&canonical).unwrap();
        let computed_digest = {
            use sha2::{Digest, Sha256};
            format!("sha256:{:x}", Sha256::digest(canonical_json.as_bytes()))
        };
        assert_eq!(declared_digest, computed_digest, "operations widget digest is stale");

        for list_name in ["speed_points", "segments"] {
            let cols = list_columns("time_remap", list_name);
            assert!(
                cols.contains(&("bezier_first", "float")),
                "time_remap.{list_name} missing bezier_first.float"
            );
            assert!(
                cols.contains(&("bezier_second", "float")),
                "time_remap.{list_name} missing bezier_second.float"
            );
        }

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        app.action("operations_page").unwrap();
        app.action("op:kind:time_remap").unwrap();

        // 1. Speed points popup exposes bezier_first and bezier_second, validates them,
        // and drives real retimed output on the MPEG-2 fixture.
        app.action("op:list:speed_points").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:cell:bezier_first"));
        assert!(app.hits.iter().any(|h| h.action == "op:cell:bezier_second"));

        // Reject invalid bezier handles without mutating rows.
        for (bad_key, bad_val) in [("bezier_first", "0"), ("bezier_first", "-1"), ("bezier_second", "abc")] {
            app.operation.fields.retain(|k, _| !k.starts_with("cell."));
            for (k, v) in [("at_seconds", "0"), ("speed", "1"), ("shape", "bezier"), (bad_key, bad_val)] {
                app.action(&format!("op:cell:{k}")).unwrap();
                app.input(v);
            }
            assert!(
                app.action("op:row").is_err(),
                "speed_points must reject {bad_key}={bad_val}"
            );
            assert!(app.operation.rows.get("speed_points").map_or(true, Vec::is_empty));
        }
        app.action("op:row-close").unwrap();

        let run_speed_points = |app: &mut App,
                                canvas: &mut Canvas,
                                b1: &str,
                                b2: &str,
                                out: &std::path::Path| -> usize {
            app.action("op:kind:time_remap").unwrap();
            app.operation.source.clear();
            app.operation.output.clear();
            app.operation.rows.clear();
            app.action("op:list:speed_points").unwrap();
            for (k, v) in [
                ("at_seconds", "0"),
                ("speed", "1"),
                ("shape", "bezier"),
                ("bezier_first", b1),
                ("bezier_second", b2),
            ] {
                app.action(&format!("op:cell:{k}")).unwrap();
                app.input(v);
            }
            app.action("op:row").unwrap();
            for (k, v) in [("at_seconds", "0.25"), ("speed", "1")] {
                app.action(&format!("op:cell:{k}")).unwrap();
                app.input(v);
            }
            app.action("op:row").unwrap();
            app.action("op:row-close").unwrap();
            for (k, v) in [
                ("source", source.to_str().unwrap()),
                ("output", out.to_str().unwrap()),
                ("bitrate_kbps", "600"),
            ] {
                app.action(&format!("op:field:{k}")).unwrap();
                app.input(v);
            }
            app.action("op:choice:interpolation:blend").unwrap();
            let payload = app.operation.payload().unwrap();
            let resolved = crate::engine_cli::operation_input("time_remap", &payload, true).unwrap();
            assert_eq!(resolved["speed_points"][0]["bezier_first"], b1.parse::<f64>().unwrap());
            assert_eq!(resolved["speed_points"][0]["bezier_second"], b2.parse::<f64>().unwrap());
            execute(app, canvas);
            let resp = app.operation.last_response.as_ref().expect(&app.operation.result);
            let frames = resp["video_frames"].as_u64().unwrap() as usize;
            assert_eq!(crate::footage::read(out).unwrap().frames.len(), frames);
            frames
        };

        let sp_high_out = data.path.join("sp_bezier_high.mp4");
        let sp_low_out = data.path.join("sp_bezier_low.mp4");
        let sp_high_frames = run_speed_points(&mut app, &mut canvas, "3.0", "3.0", &sp_high_out);
        let sp_low_frames = run_speed_points(&mut app, &mut canvas, "0.25", "0.25", &sp_low_out);
        assert!(
            sp_high_frames > sp_low_frames,
            "expected higher bezier control speeds to produce more frames ({sp_high_frames} vs {sp_low_frames})"
        );

        // 2. Segments popup exposes bezier_first and bezier_second for play segments,
        // rejects them on hold segments, and drives real retimed output.
        app.action("op:kind:time_remap").unwrap();
        app.operation.rows.clear();
        app.action("op:list:segments").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:cell:bezier_first"));
        assert!(app.hits.iter().any(|h| h.action == "op:cell:bezier_second"));

        for (k, v) in [
            ("kind", "hold"),
            ("at", "0"),
            ("duration", "0.1"),
            ("bezier_first", "1.5"),
        ] {
            app.action(&format!("op:cell:{k}")).unwrap();
            app.input(v);
        }
        assert!(
            app.action("op:row").is_err(),
            "hold segment must reject bezier_first"
        );
        assert!(app.operation.rows.get("segments").map_or(true, Vec::is_empty));
        app.action("op:row-close").unwrap();

        let run_segment = |app: &mut App,
                           canvas: &mut Canvas,
                           b1: &str,
                           b2: &str,
                           out: &std::path::Path| -> usize {
            app.action("op:kind:time_remap").unwrap();
            app.operation.source.clear();
            app.operation.output.clear();
            app.operation.rows.clear();
            app.action("op:list:segments").unwrap();
            for (k, v) in [
                ("kind", "play"),
                ("start", "0"),
                ("end", "0.25"),
                ("from_speed", "1"),
                ("to_speed", "1"),
                ("direction", "forward"),
                ("shape", "bezier"),
                ("bezier_first", b1),
                ("bezier_second", b2),
            ] {
                app.action(&format!("op:cell:{k}")).unwrap();
                app.input(v);
            }
            app.action("op:row").unwrap();
            app.action("op:row-close").unwrap();
            for (k, v) in [
                ("source", source.to_str().unwrap()),
                ("output", out.to_str().unwrap()),
                ("bitrate_kbps", "600"),
            ] {
                app.action(&format!("op:field:{k}")).unwrap();
                app.input(v);
            }
            app.action("op:choice:interpolation:blend").unwrap();
            let payload = app.operation.payload().unwrap();
            let resolved = crate::engine_cli::operation_input("time_remap", &payload, true).unwrap();
            assert_eq!(resolved["segments"][0]["bezier_first"], b1.parse::<f64>().unwrap());
            assert_eq!(resolved["segments"][0]["bezier_second"], b2.parse::<f64>().unwrap());
            execute(app, canvas);
            let resp = app.operation.last_response.as_ref().expect(&app.operation.result);
            let frames = resp["video_frames"].as_u64().unwrap() as usize;
            assert_eq!(crate::footage::read(out).unwrap().frames.len(), frames);
            frames
        };

        let seg_high_out = data.path.join("seg_bezier_high.mp4");
        let seg_low_out = data.path.join("seg_bezier_low.mp4");
        let seg_high_frames = run_segment(&mut app, &mut canvas, "3.0", "3.0", &seg_high_out);
        let seg_low_frames = run_segment(&mut app, &mut canvas, "0.25", "0.25", &seg_low_out);
        assert!(
            seg_high_frames > seg_low_frames,
            "expected higher bezier control speeds on play segment to produce more frames ({seg_high_frames} vs {seg_low_frames})"
        );
    }

    #[test]
    fn video_stabilizer_panel_applies_live_defaults_and_publishes_a_movie() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("stabilisation-panel");
        let source = data.path.join("input.mp4");
        let output = data.path.join("output.mkv");
        let mut movie = crate::footage::MovieSink::create(&source, 64, 48, (25, 1), 2000, None).unwrap();
        for shift in [0, 2, 0, 2] {
            let mut pixels = Vec::new();
            for y in 0..48 {
                for x in 0..64 {
                    let v = ((x + shift) * 19 + y * 13 + x * y) as u8;
                    pixels.extend_from_slice(&[v, v, v, 255]);
                }
            }
            movie.push_bgra(&pixels).unwrap();
        }
        movie.finish().unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1440, 900);
        app.action(r#"cfg:set:video_stabilizer:{"smoothing_window":5,"border":"zoom","rolling_shutter":true,"workers":2}"#).unwrap();
        assert!(app.action(r#"cfg:set:video_stabilizer:{"output":"elsewhere.mkv"}"#).is_err());
        app.action("operations_page").unwrap();
        let page = operation_names().iter().position(|k| *k == "video_stabilizer").unwrap() / 4;
        app.action(&format!("op:page:{page}")).unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:kind:video_stabilizer"));
        app.action("op:kind:video_stabilizer").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.remap_defaults["border"], "zoom");
        assert_eq!(app.operation.remap_defaults["estimator"], "both");
        for key in ["op:field:source", "op:field:output", "op:choice:border:mirror",
                    "op:toggle:rolling_shutter", "op:choice:estimator:block", "op:fields:1"] {
            assert!(app.hits.iter().any(|h| h.action == key), "{key}");
        }
        for (key, path) in [("source", &source), ("output", &output)] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(path.to_str().unwrap());
        }
        app.action("op:choice:border:mirror").unwrap();
        assert!(app.operation.effective_bool("rolling_shutter"));
        let initial: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert!(initial.get("rolling_shutter").is_none());
        app.action("op:toggle:rolling_shutter").unwrap();
        let edited: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(edited["rolling_shutter"], false);
        app.action("op:choice:estimator:block").unwrap();
        app.draw(&mut canvas);
        let snapshot = |canvas: &mut Canvas, name: &str| {
            if let Some(dir) = std::env::var_os("DISC_STABILIZER_SNAPSHOTS") {
                let path = PathBuf::from(dir).join(format!("{name}.png"));
                canvas.save_snapshot(path.to_str().unwrap(), name);
            }
        };
        snapshot(&mut canvas, "stabilisation-controls");
        app.action("op:fields:1").unwrap();
        app.draw(&mut canvas);
        for key in ["block_size", "search_range", "estimator_scale", "workers", "bitrate_kbps", "audio_bitrate_kbps"] {
            assert!(app.hits.iter().any(|h| h.action == format!("op:field:{key}")), "{key}");
        }
        app.action("op:field:block_size").unwrap();
        app.input("8");
        execute(&mut app, &mut canvas);
        let response = app.operation.last_response.as_ref().expect(&app.operation.result);
        assert_eq!(response["frames"], 4, "{response}");
        assert_eq!(response["border"], "mirror");
        assert_eq!(response["estimator"], "block");
        assert_eq!(response["block_size"], 8);
        assert_eq!(response["rolling_shutter"], false);
        assert_eq!(response["workers"], 2);
        assert_eq!(response["smoothing_window"], 5);
        let lines = format_video_stabilizer_lines(response);
        assert!(lines.iter().any(|line| line.contains("4 pictures")));
        assert_eq!(crate::footage::read(&output).unwrap().frames.len(), 4);
        app.draw(&mut canvas);
        snapshot(&mut canvas, "stabilisation-output");
    }

    #[test]
    fn operations_render_with_live_settings_and_preview_the_written_movie() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("operations");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "operations_page"));
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);
        for control in [
            "op:action:send",
            "op:action:listen",
            "op:role:rendezvous",
            "op:kind:render_queue",
        ] {
            assert!(app.hits.iter().any(|h| h.action == control));
        }
        app.action("op:action:listen").unwrap();
        assert_eq!(app.operation.role, "listener");
        app.action("op:kind:render_queue").unwrap();
        let source = data.path.join("movie.m2v");
        let output = data.path.join("movie.mp4");
        fs::write(
            &source,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 3,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            }),
        )
        .unwrap();
        let settings = data.path.join("studio.json");
        fs::write(&settings, "{broken").unwrap();
        for (key, value) in [
            ("source", source.to_str().unwrap()),
            ("output", output.to_str().unwrap()),
            ("workers", "1"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.result.contains("studio.json"),
            "{}",
            app.operation.result
        );
        assert!(!output.exists());
        fs::write(&settings, r#"{"overrides":{"render.workers":2}}"#).unwrap();
        execute(&mut app, &mut canvas);
        let job: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(job["workers"], 2);
        assert_eq!(job["frames"], 3);
        let tracks = crate::media_pipeline::mp4::read_tracks(&output).unwrap();
        assert!(tracks.iter().any(|t| t.is_video() && t.sizes.len() == 3));
        assert!(app.hits.iter().any(|h| h.action == "op:preview"));
        app.action("op:preview").unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while app.viewport.stats().published == 0 {
            app.poll();
            assert!(
                app.prev_error.is_empty() && Instant::now() < deadline,
                "Preview failed {}",
                app.prev_error
            );
            thread::sleep(Duration::from_millis(5));
        }
        app.action("close").unwrap();
        assert!(app.page == Page::Operations);
        let listen = std::net::UdpSocket::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .to_string();
        let received = data.path.join("received.m2v");
        let request = serde_json::json!({"action":"listen","bind":listen,"output":received,"timeout_ms":5000});
        let receiver = thread::spawn(move || crate::stream::operation(&request));
        app.action("op:kind:transport_srt").unwrap();
        app.action("op:field:peer").unwrap();
        app.input(&listen);
        app.action("op:field:timeout_ms").unwrap();
        app.input("5000");
        thread::sleep(Duration::from_millis(80));
        execute(&mut app, &mut canvas);
        let sent: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert!(sent["packet_count"].as_u64().unwrap() > 0);
        assert_eq!(sent["bytes"], receiver.join().unwrap().unwrap()["bytes"]);
        assert_eq!(fs::read(received).unwrap(), fs::read(source).unwrap());
    }

    #[test]
    fn recording_recovery_prompt_launch_selection_and_decisions() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("recovery-panel");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        let first = data.path.join("first.ts");
        let second = data.path.join("second.ts");
        let mut stream = vec![0u8; 376];
        stream[0] = 0x47;
        stream[188] = 0x47;
        fs::write(&first, &stream).unwrap();
        fs::write(&second, &stream).unwrap();
        let config = data.path.join("studio.json");
        let settings = |enabled| serde_json::json!({"overrides": {
            "recording.recovery_prompt_enabled": enabled,
            "recording_recovery_prompt": serde_json::json!({"path": first}).to_string(),
        }}).to_string();
        fs::write(&config, settings(false)).unwrap();
        app.offer_recording_recovery().unwrap();
        assert!(app.page != Page::Operations);
        fs::write(&config, settings(true)).unwrap();
        app.offer_recording_recovery().unwrap();
        assert!(app.page == Page::Operations);
        assert_eq!(app.operation.kind, "recording_recovery_prompt");
        assert_eq!(app.operation.action, "list");
        assert_eq!(app.operation.last_response.as_ref().unwrap()["count"], 2);
        assert_eq!(app.operation.field("path"), first.to_str().unwrap());
        app.draw(&mut canvas);
        for key in crate::recording_recovery_prompt::ACTIONS {
            assert!(app.hits.iter().any(|hit| hit.action == format!("op:action:{key}")));
        }
        assert!(app.hits.iter().any(|hit| hit.action == "op:recording:1"));
        if let Some(path) = std::env::var_os("RECOVERY_PANEL_SNAPSHOT") {
            fs::write(path, crate::snapshot_png::encode(1200, 750, canvas.data(), &[])).unwrap();
        }
        app.action("op:recording:1").unwrap();
        app.action("op:action:discard").unwrap();
        let request: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(request, serde_json::json!({"action":"discard","path":second}));
        execute(&mut app, &mut canvas);
        assert!(first.exists() && !second.exists(), "{}", app.operation.result);
        app.action("op:action:restore").unwrap();
        execute(&mut app, &mut canvas);
        assert_eq!(fs::read(&second).unwrap(), stream);
        app.action("op:action:keep_partial").unwrap();
        execute(&mut app, &mut canvas);
        app.action("op:action:list").unwrap();
        assert_eq!(app.operation.payload().unwrap(), r#"{"action":"list"}"#);
        execute(&mut app, &mut canvas);
        let response = app.operation.last_response.as_ref().unwrap();
        assert_eq!(response["count"], 1);
        assert_eq!(response["recordings"][0]["path"], first.to_str().unwrap());
        let lines = format_recording_recovery_prompt_lines(response);
        assert!(lines.iter().any(|line| line == "1 unfinished recording"));
        assert!(lines.iter().any(|line| line.contains("first.ts")));
        assert!(lines.iter().all(|l| !l.starts_with('{')));
    }

    #[test]
    fn operations_catalog_has_no_orphan_disc_mastering_and_formats_drive_results_cleanly() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("drive-gui-results");
        let names = operation_names();
        assert!(
            names.contains(&"disc_mastering"),
            "disc_mastering must be wired in the Operations catalog"
        );
        const STUDIO_ACTIONS: &[&str] = &[
            "replay_save",
            "capture_start",
            "capture_stop",
            "scene_new",
            "scene_switch",
            "source_switch",
            "audio_mute",
            "audio_gain",
            "studio_status",
        ];
        for name in &names {
            let wired = crate::settings_registry::OPERATIONS.iter().any(|op| op.0 == *name)
                || STUDIO_ACTIONS.contains(name);
            assert!(wired, "Operations control {name} has no backend wiring");
        }

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();

        // 1. Disc identity on book_of_life: labeled lines with 29 feature chapters, no raw JSON.
        let book_of_life = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/book_of_life");
        app.action("op:kind:disc_identify").unwrap();
        app.action("op:field:path").unwrap();
        app.input(book_of_life.to_str().unwrap());
        app.action("op:field:volume_label").unwrap();
        app.input("BOOK_OF_LIFE");
        execute(&mut app, &mut canvas);
        let (id_lines, _) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("disc_identify formats labeled lines");
        assert!(id_lines.iter().any(|l| l == "Kind: Mounted disc"), "{id_lines:?}");
        assert!(id_lines.iter().any(|l| l.contains("Title 2") && l.contains("29 chapter")), "{id_lines:?}");
        assert!(id_lines.iter().any(|l| l.contains("Chapter 01") && l.contains("00:00:00")), "{id_lines:?}");
        assert!(id_lines.iter().any(|l| l.contains("Chapter 29") && l.contains("01:35:26")), "{id_lines:?}");
        assert!(!id_lines.iter().any(|l| l.trim() == "{" || l.contains("\"chapters\"")), "{id_lines:?}");
        app.draw(&mut canvas);
        let snap_dir = data.path.join("snaps");
        fs::create_dir_all(&snap_dir).unwrap();
        fs::write(
            snap_dir.join("gui-disc-identify.png"),
            crate::snapshot_png::encode(1200, 750, canvas.data(), &[]),
        )
        .unwrap();

        // 2. Optical drive watcher: labeled lines, real polling, no render-queue summary lines.
        app.action("op:kind:drive_watch").unwrap();
        app.action("op:field:poll_interval_ms").unwrap();
        app.input("50");
        app.action("op:field:polls").unwrap();
        app.input("2");
        execute(&mut app, &mut canvas);
        let (watch_lines, _) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("drive_watch formats labeled lines");
        assert!(watch_lines.iter().any(|l| l.starts_with("Watcher:") && l.contains("Polls: 2")), "{watch_lines:?}");
        assert!(!watch_lines.iter().any(|l| l.contains("dead_lettered") || l.contains("Throughput")), "{watch_lines:?}");
        assert!(!watch_lines.iter().any(|l| l.trim() == "{"), "{watch_lines:?}");
        app.draw(&mut canvas);
        fs::write(
            snap_dir.join("gui-drive-watch.png"),
            crate::snapshot_png::encode(1200, 750, canvas.data(), &[]),
        )
        .unwrap();

        // 3. Failed Drive health (non-optical path): surfaces unavailable condition and fault text.
        app.action("op:kind:drive_health").unwrap();
        app.action("op:field:path").unwrap();
        app.input(data.path.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let (fault_lines, _) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("failed drive_health formats fault lines");
        assert!(fault_lines.iter().any(|l| l == "Condition: unavailable."), "{fault_lines:?}");
        assert!(
            fault_lines.iter().any(|l| l.starts_with("Fault:"))
                && fault_lines.join(" ").contains("not an optical drive"),
            "{fault_lines:?}"
        );
        assert!(!fault_lines.iter().any(|l| l.contains("No readings are recorded yet.")), "{fault_lines:?}");
        app.draw(&mut canvas);
        fs::write(
            snap_dir.join("gui-drive-health-fault.png"),
            crate::snapshot_png::encode(1200, 750, canvas.data(), &[]),
        )
        .unwrap();

        // 4. Crash-safe recovery & replay clip & studio status render clean wrapped labeled lines with zero raw JSON.
        let recover_sample = serde_json::json!({
            "path": "/tmp/recordings/very-long-session-directory-name-for-wrapping-verification-check",
            "recovered": 1,
            "files": [{
                "path": "/tmp/recordings/very-long-session-directory-name-for-wrapping-verification-check/interrupted-capture-001.mp4",
                "recovered": true,
                "fragments": 4,
                "file_bytes": 2_097_152,
                "dropped_bytes": 512,
                "tracks": [{ "samples": 120, "keyframes": 4, "duration_ms": 4000 }]
            }]
        });
        let (rec_lines, _) = operation_result_lines(
            "crash_safe_recover",
            Some(&recover_sample),
            &recover_sample.to_string(),
        )
        .expect("crash_safe_recover formats labeled lines");
        assert!(rec_lines.iter().any(|l| l.contains("Recovery: 1 of 1 recording(s) recovered")), "{rec_lines:?}");
        assert!(rec_lines.iter().any(|l| l.contains("State: Recovered") && l.contains("Fragments: 4")), "{rec_lines:?}");
        assert!(rec_lines.iter().any(|l| l.contains("Track 1: 120 sample(s)")), "{rec_lines:?}");
        assert!(rec_lines.iter().all(|l| l.chars().count() <= 108), "{rec_lines:?}");
        assert!(!rec_lines.iter().any(|l| l.trim() == "{" || l.contains("\"files\"")), "{rec_lines:?}");

        let replay_sample = serde_json::json!({
            "format": "mp4",
            "mode": "Standard Mode",
            "saved": "/tmp/replay-clips/very-long-replay-clip-name-for-wrapping-verification-check/clip-5s.mp4",
            "requested_duration_seconds": 5,
            "duration_ms": 4967,
            "retention_grown": true,
            "canvas_width": 1280,
            "canvas_height": 720,
            "packet_count": 152,
            "video_packet_count": 150,
            "audio_packet_count": 2,
            "byte_count": 524_288,
            "audio_encoding": "aac",
            "audio_sample_rate": 48_000,
            "audio_channels": 2,
            "starts_at_keyframe": true,
            "front_trimmed": false,
            "extended_by_ms": 0
        });
        let (rep_lines, _) = operation_result_lines(
            "replay_save",
            Some(&replay_sample),
            &replay_sample.to_string(),
        )
        .expect("replay_save formats labeled lines");
        assert!(rep_lines.iter().any(|l| l.contains("Replay clip: saved (MP4)") && l.contains("Standard Mode")), "{rep_lines:?}");
        assert!(rep_lines.iter().any(|l| l.contains("requested 5 s") && l.contains("actual 4.967 s")), "{rep_lines:?}");
        assert!(rep_lines.iter().all(|l| l.chars().count() <= 108), "{rep_lines:?}");
        assert!(!rep_lines.iter().any(|l| l.trim() == "{" || l.contains("\"retention_grown\"")), "{rep_lines:?}");

        let status_sample = serde_json::json!({
            "capture": {"running": false},
            "stream": {"running": false},
            "workspace": {"mode": "standard", "container": "mp4", "nle_frame_timing": "cfr", "color_space": "rec709"},
            "scene": {"name": "Main", "count": 1, "transition": "cut"},
            "encoder": {"codec": "h264", "preference": "auto"},
            "replay": {
                "mode": "Standard Mode",
                "retention_ms": 12_000,
                "retention_seconds": 12,
                "budget_bytes": 8_388_608,
                "packet_count": 48,
                "resident_bytes": 131_072,
                "headroom": 8_257_536,
                "span_ms": 4_800
            }
        });
        let (st_lines, _) = operation_result_lines(
            "studio_status",
            Some(&status_sample),
            &status_sample.to_string(),
        )
        .expect("studio_status formats labeled lines");
        assert!(st_lines.iter().any(|l| l.contains("Replay buffer: Standard Mode") && l.contains("12 s")), "{st_lines:?}");
        assert!(st_lines.iter().all(|l| l.chars().count() <= 108), "{st_lines:?}");
        assert!(!st_lines.iter().any(|l| l.trim() == "{" || l.contains("\"budget_bytes\"")), "{st_lines:?}");

        // Error formatting for replay_save and crash_safe_recover wraps cleanly with zero raw JSON.
        let (err_lines, _) = operation_result_lines(
            "crash_safe_recover",
            None,
            "Error: crash_safe_recover: unknown field \"bogus\"",
        )
        .expect("crash_safe_recover error formats wrapped lines");
        assert!(err_lines.iter().any(|l| l.starts_with("Error:") && l.contains("unknown field")), "{err_lines:?}");
    }

    #[test]
    fn memory_budget_and_network_delivery_ui_layout_and_readable_results() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("budget-delivery-ui");
        let saved = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:memory_budget").unwrap();
        app.draw(&mut canvas);

        // Action row 2 (load, unload, touch) must sit strictly above the mode choice row
        // and its "mode" label (at top = 316, choice buttons at top + 22 = 338).
        let mode_btn = app
            .hits
            .iter()
            .find(|h| h.action == "op:choice:mode:standard")
            .expect("standard mode choice button");
        let mode_label_y = mode_btn.y - 22;
        for action in ["op:action:load", "op:action:unload", "op:action:touch"] {
            let hit = app
                .hits
                .iter()
                .find(|h| h.action == action)
                .unwrap_or_else(|| panic!("missing {action}"));
            assert!(
                hit.y + hit.h < mode_label_y,
                "{action} bottom ({}) overlaps mode label ({mode_label_y})",
                hit.y + hit.h
            );
        }

        // Selecting a mode while on Status must not pollute the Status payload.
        app.action("op:choice:mode:performance").unwrap();
        let status_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(status_payload, serde_json::json!({"action": "status"}));

        // Running Status populates last_response and formats clean labeled lines (no raw JSON).
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("status response present");
        let lines = format_memory_budget_lines(resp, 7);
        assert!(lines.len() >= 5, "{lines:?}");
        assert!(lines.iter().all(|(text, _, _)| !text.trim_start().starts_with('{')));
        assert!(lines.iter().any(|(text, _, _)| text.starts_with("Memory budget:")));
        assert!(lines.iter().any(|(text, _, _)| text.starts_with("Host memory:")));
        assert!(lines.iter().any(|(text, _, _)| text.starts_with("Resident:")));

        // Network delivery: Deliver and Verify (including tampered failure) produce readable lines.
        let src = data.path.join("sample.bin");
        let dst = data.path.join("dest");
        fs::create_dir_all(&dst).unwrap();
        fs::write(&src, vec![0x42u8; 4096]).unwrap();

        app.action("op:kind:network_delivery").unwrap();
        app.action("op:field:source").unwrap();
        app.input(src.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(dst.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let deliver_resp = app
            .operation
            .last_response
            .as_ref()
            .expect("deliver response present");
        let deliver_lines = format_network_delivery_lines(deliver_resp, 6);
        assert!(deliver_lines.iter().any(|(t, _, _)| t.starts_with("Deliver: Verified")));
        assert!(deliver_lines.iter().any(|(t, _, _)| t.starts_with("Destination:")));
        assert!(deliver_lines.iter().any(|(t, _, _)| t.starts_with("SHA-256:")));
        assert!(deliver_lines.iter().all(|(t, _, _)| !t.trim_start().starts_with('{')));

        // Switching to Verify must strip deliver-only fields from the payload and show clean lines.
        app.action("op:action:verify").unwrap();
        let verify_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            verify_payload,
            serde_json::json!({"action": "verify", "output": dst.to_str().unwrap()})
        );
        execute(&mut app, &mut canvas);
        let verify_resp = app
            .operation
            .last_response
            .as_ref()
            .expect("verify response present");
        let verify_lines = format_network_delivery_lines(verify_resp, 6);
        assert!(verify_lines.iter().any(|(t, _, _)| t.starts_with("Verify: 1 verified  ·  0 failed")));

        // Tamper the delivered file: Verify fails honestly and GUI still renders readable failure lines.
        fs::write(dst.join("sample.bin"), vec![0x99u8; 4096]).unwrap();
        execute(&mut app, &mut canvas);
        let failed_resp = app
            .operation
            .last_response
            .as_ref()
            .expect("failed verify response still parsed for GUI");
        let failed_lines = format_network_delivery_lines(failed_resp, 6);
        assert!(failed_lines.iter().any(|(t, _, _)| t.starts_with("Verify: 0 verified  ·  1 failed")));
        assert!(failed_lines.iter().any(|(t, _, _)| t.starts_with("FAILED  sample.bin")));
        assert!(failed_lines.iter().all(|(t, _, _)| !t.trim_start().starts_with('{')));
    }

    #[test]
    fn the_encoder_and_scheduler_commands_reach_the_engine_through_the_panel() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("codec-widget-commands");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();

        // The encoder tuning command is a declared choice field. Selecting it
        // carries the command to the engine like every other field, and the
        // operation runs against the real host encoder.
        app.action("op:kind:hw_encoder_tuning").unwrap();
        assert!(
            app.operation.effective_bool("hardware"),
            "GUI hardware toggle must default to true to match engine default"
        );
        app.action("op:choice:action:renegotiate").unwrap();
        app.action("op:choice:codec:hevc").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["action"], "renegotiate");
        assert_eq!(payload["codec"], "hevc");
        execute(&mut app, &mut canvas);
        let report: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(report["operation"], "hw_encoder_tuning");
        assert_eq!(report["action"], "renegotiate");
        assert_eq!(report["codec_request"], "HEVC");
        assert_eq!(report["hardware_preferred"], true);
        assert!(report["attempts"].as_array().is_some_and(|a| !a.is_empty()));
        let (tuning_lines, _) = operation_result_lines(
            "hw_encoder_tuning",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("hw_encoder_tuning formats human-readable lines");
        assert!(tuning_lines[0].starts_with("Platform:"), "{tuning_lines:?}");
        assert!(tuning_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{tuning_lines:?}");

        // Toggling hardware once turns it to false and sends hardware=false.
        app.action("op:toggle:hardware").unwrap();
        assert!(!app.operation.effective_bool("hardware"));
        let toggled_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(toggled_payload["hardware"], false);

        // The scheduler command travels the same way.
        app.action("op:kind:workload_scheduler").unwrap();
        app.action("op:choice:action:status").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["action"], "status");
        execute(&mut app, &mut canvas);
        let report: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(report["operation"], "workload_scheduler");
        assert_eq!(report["action"], "status");
        assert!(report["devices"]["accelerators"].is_array());
        let (sched_lines, _) = operation_result_lines(
            "workload_scheduler",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("workload_scheduler formats human-readable lines");
        assert!(sched_lines[0].starts_with("Scheduler:"), "{sched_lines:?}");
        assert!(sched_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{sched_lines:?}");

        // The kernel command too.
        app.action("op:kind:accel_kernels").unwrap();
        app.action("op:choice:action:scan").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["action"], "scan");
        execute(&mut app, &mut canvas);
        let report: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(report["operation"], "accel_kernels");
        assert!(report["engines"].as_array().is_some_and(|e| !e.is_empty()));
        let (kernel_lines, _) = operation_result_lines(
            "accel_kernels",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("accel_kernels formats human-readable lines");
        assert!(
            kernel_lines[0].starts_with("Accelerator kernels:"),
            "{kernel_lines:?}"
        );
        assert!(kernel_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{kernel_lines:?}");
    }

    #[test]
    fn format_accel_kernels_lines_renders_execution_vram_and_accelerator_budget() {
        let executed_payload = serde_json::json!({
            "operation": "accel_kernels",
            "action": "dispatch",
            "platform": "linux",
            "kernel": "Lanczos3",
            "budget": {
                "mode": "standard",
                "system_total_bytes": 64u64 << 30,
                "system_ceiling_bytes": 32u64 << 30,
                "accelerator_total_bytes": 24u64 << 30,
                "accelerator_available_bytes": 20u64 << 30,
                "accelerator_ceiling_bytes": 12u64 << 30,
                "unified": false
            },
            "devices": [{ "kind": "GPU", "name": "nvidia", "path": "/dev/dri/renderD128" }],
            "engines": [
                {
                    "engine": "Vulkan",
                    "present": true,
                    "enabled": true,
                    "eligible": true,
                    "vector_bytes": 0,
                    "workgroup": [1024, 1024, 64],
                    "device_bytes": 24u64 << 30
                }
            ],
            "source": { "format": "Gray8", "width": 320, "height": 240 },
            "target": { "format": "Gray8", "width": 640, "height": 480 },
            "tile": { "width": 256, "height": 256 },
            "receipt": {
                "dispatches": [{}],
                "output": { "planes": 1, "bytes": 307200 },
                "deterministic": true
            },
            "execution": {
                "engine": "Vulkan",
                "backend": "CUDA (NVIDIA GeForce RTX 3090)",
                "kernel": "Lanczos3",
                "bound": "Vulkan binding for graph 0: 1 node(s), 1 descriptor set(s)",
                "executed": true,
                "verified": true,
                "tiles_executed": 6,
                "device_samples": 307200,
                "device_budget_bytes": 12u64 << 30,
                "max_abs_diff": 0
            }
        });
        let lines = format_accel_kernels_lines(&executed_payload);
        let joined = lines.join(" ");
        assert!(joined.contains("accel ceiling 12.00 GiB / 24.00 GiB"), "{joined}");
        assert!(joined.contains("CUDA (NVIDIA GeForce RTX 3090)"), "{joined}");
        assert!(joined.contains("verified (max err 0)"), "{joined}");
        assert!(joined.contains("VRAM: 24.00 GiB"), "{joined}");

        let fallback_payload = serde_json::json!({
            "operation": "accel_kernels",
            "action": "dispatch",
            "platform": "linux",
            "kernel": "Bicubic",
            "budget": {
                "mode": "standard",
                "system_total_bytes": 64u64 << 30,
                "system_ceiling_bytes": 32u64 << 30,
                "accelerator_total_bytes": 0,
                "accelerator_available_bytes": 0,
                "accelerator_ceiling_bytes": 0,
                "unified": true
            },
            "devices": [],
            "engines": [],
            "source": { "format": "Gray8", "width": 64, "height": 64 },
            "target": { "format": "Gray8", "width": 128, "height": 128 },
            "tile": { "width": 64, "height": 64 },
            "receipt": {
                "dispatches": [{}],
                "output": { "planes": 1, "bytes": 16384 },
                "deterministic": true
            },
            "execution": {
                "engine": "CPU",
                "backend": "CPU reference",
                "executed": false,
                "error": "no eligible accelerator engine is exposed"
            }
        });
        let fb_lines = format_accel_kernels_lines(&fallback_payload).join("\n");
        assert!(fb_lines.contains("unified with system RAM"), "{fb_lines}");
        assert!(fb_lines.contains("Fallback: no eligible accelerator"), "{fb_lines}");
    }

    #[test]
    fn the_codec_widget_commands_reach_the_engine_through_the_panel() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("codec-widget-command-list");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:codec_widgets").unwrap();

        // The widget commands are a declared list; each row names a widget and
        // the command it runs, and the row reaches the engine as an object.
        app.action("op:list:commands").unwrap();
        app.action("op:cell:widget").unwrap();
        app.input("widget.disc-library.encoder-telemetry");
        app.action("op:cell:command").unwrap();
        app.input("renegotiate_encoder");
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            payload["commands"][0]["widget"],
            "widget.disc-library.encoder-telemetry"
        );
        assert_eq!(payload["commands"][0]["command"], "renegotiate_encoder");
        execute(&mut app, &mut canvas);
        let report: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(report["operation"], "codec_widgets");
        assert_eq!(report["outcomes"][0]["command"], "renegotiate_encoder");
        assert_eq!(
            report["state"]["widget.disc-library.encoder-telemetry"]["state"],
            "measured"
        );
        let (widget_lines, _) = operation_result_lines(
            "codec_widgets",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("codec_widgets formats human-readable lines");
        assert!(
            widget_lines[0].starts_with("Encoder telemetry"),
            "{widget_lines:?}"
        );
        assert!(widget_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{widget_lines:?}");
    }

    #[test]
    fn library_catalog_operations_tab_formats_human_readable_lines_and_handles_pager_and_save() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("library-catalog-ops-tab");
        let library = data.path.join("library");
        let dest = data.path.join("dest");
        fs::create_dir_all(library.join("Movies")).unwrap();
        fs::create_dir_all(&dest).unwrap();
        let solo = library.join("Movies/Solo.Film.2024.mp4");
        let kept = library.join("Movies/Kept.Film.2024.mp4");
        fs::write(&solo, b"solo media bytes").unwrap();
        fs::write(&kept, b"kept media bytes").unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.kind, "transport_srt");

        // Page to the page containing Local media library via op:page: and verify
        // transport_srt buttons are no longer visible while Local media library is active.
        let lib_index = operation_names()
            .iter()
            .position(|name| *name == "library_catalog")
            .expect("library_catalog listed in Operations");
        let lib_page = lib_index / 4;
        for step in 1..=lib_page {
            app.action(&format!("op:page:{step}")).unwrap();
        }
        app.action("op:kind:library_catalog").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.kind, "library_catalog");
        assert_eq!(app.operation.action, "status");
        for forbidden in ["op:action:send", "op:role:caller", "op:role:listener", "op:role:rendezvous"] {
            assert!(
                !app.hits.iter().any(|h| h.action == forbidden),
                "stale transport/SRT button {forbidden} still visible on library_catalog"
            );
        }
        for expected in [
            "op:action:scan",
            "op:action:report",
            "op:action:save",
            "op:action:recover",
            "op:action:status",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == expected),
                "missing library_catalog action button {expected}"
            );
        }

        // 1. Status on a fresh directory: human-readable lines, zero raw JSON, does not create folder.
        let default_cat = data.path.join("library-catalog");
        assert!(!default_cat.exists());
        execute(&mut app, &mut canvas);
        assert!(!default_cat.exists(), "read-only status must not create library-catalog dir");
        let (status_lines, _) = operation_result_lines(
            "library_catalog",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("library_catalog status formats human-readable lines");
        assert!(status_lines[0].starts_with("Library catalog status:"), "{status_lines:?}");
        assert!(status_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{status_lines:?}");
        assert!(status_lines.iter().all(|l| l.chars().count() <= 108), "{status_lines:?}");

        // 2. Scan: switches to scan action, enters root, formats labeled scan summary.
        app.action("op:action:scan").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:field:root"));
        app.action("op:field:root").unwrap();
        app.input(library.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let (scan_lines, _) = operation_result_lines(
            "library_catalog",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("library_catalog scan formats human-readable lines");
        assert!(scan_lines[0].starts_with("Library catalog scan:"), "{scan_lines:?}");
        assert!(scan_lines.iter().any(|l| l.starts_with("Changes:")), "{scan_lines:?}");
        assert!(scan_lines.iter().any(|l| l.contains("Solo Film 2024")), "{scan_lines:?}");
        assert!(scan_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{scan_lines:?}");

        // 3. Save: source:path field is exposed in Operations tab and save succeeds cleanly.
        app.action("op:action:save").unwrap();
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "op:field:source"),
            "save action must expose source field"
        );
        assert!(app.hits.iter().any(|h| h.action == "op:field:destination"));
        app.action("op:field:source").unwrap();
        app.input(kept.to_str().unwrap());
        app.action("op:field:destination").unwrap();
        app.input(dest.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(dest.join("Kept.Film.2024.mp4").is_file(), "saved file landed on destination");
        let (save_lines, _) = operation_result_lines(
            "library_catalog",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("library_catalog save formats human-readable lines");
        assert!(save_lines[0].starts_with("Library catalog save: verified and committed"), "{save_lines:?}");
        assert!(save_lines.iter().any(|l| l.starts_with("SHA-256:")), "{save_lines:?}");
        assert!(save_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{save_lines:?}");

        // 4. Delete Solo.Film.2024.mp4, rescan, then report marks it missing cleanly.
        fs::remove_file(&solo).unwrap();
        app.action("op:action:scan").unwrap();
        execute(&mut app, &mut canvas);
        app.action("op:action:report").unwrap();
        execute(&mut app, &mut canvas);
        let (report_lines, _) = operation_result_lines(
            "library_catalog",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("library_catalog report formats human-readable lines");
        assert!(report_lines[0].starts_with("Library catalog report:") && report_lines[0].contains("1 missing"), "{report_lines:?}");
        assert!(report_lines.iter().any(|l| l.starts_with("Missing:") && l.contains("Solo Film 2024")), "{report_lines:?}");
        assert!(report_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{report_lines:?}");

        // 5. Recover: formats labeled recovery summary.
        app.action("op:action:recover").unwrap();
        execute(&mut app, &mut canvas);
        let (recover_lines, _) = operation_result_lines(
            "library_catalog",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("library_catalog recover formats human-readable lines");
        assert!(recover_lines[0].starts_with("Library catalog recovery:"), "{recover_lines:?}");
        assert!(recover_lines.iter().any(|l| l.contains("Confirmed")), "{recover_lines:?}");
        assert!(recover_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{recover_lines:?}");

        // 6. Error lines format cleanly with zero raw JSON.
        let (err_lines, _) = operation_result_lines(
            "library_catalog",
            None,
            "Error: library_catalog: unknown field \"bogus_field\"",
        )
        .expect("library_catalog error formats wrapped lines");
        assert!(err_lines[0].starts_with("Error:") && err_lines[0].contains("bogus_field"), "{err_lines:?}");
        assert!(err_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{err_lines:?}");
    }

    #[test]
    fn yolo_mode_segmented_controls_and_readable_results_across_operations_and_settings_ui() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let data = crate::overrides::TestDataDir::new("yolo-ui-segmented");
        let saved = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::overrides::clear_cli_overrides();
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // 1. Operations UI offers Standard / Performance / YOLO segmented controls.
        app.action("operations_page").unwrap();
        app.action("op:kind:memory_budget").unwrap();
        app.draw(&mut canvas);
        for ctrl in [
            "op:choice:mode:standard",
            "op:choice:mode:performance",
            "op:choice:mode:yolo",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == ctrl),
                "Operations UI missing segmented control {ctrl}"
            );
        }

        // Configure YOLO via Operations UI and confirm readable lines (zero raw JSON, zero Live Config).
        app.action("op:action:configure").unwrap();
        app.action("op:choice:mode:yolo").unwrap();
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("YOLO configure response present");
        assert_eq!(resp["mode"], serde_json::json!("YOLO"));
        let lines = format_memory_budget_lines(resp, 8);
        assert!(
            lines.iter().all(|(t, _, _)| !t.trim_start().starts_with('{') && !t.contains("Live Config")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|(t, _, _)| t.contains("YOLO mode") && t.contains("Unbounded")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|(t, _, _)| t.contains("Runtime:") && t.contains("Lifted (YOLO)")),
            "{lines:?}"
        );

        // Switch back to Standard via Operations UI and confirm 50% budget is restored.
        app.action("op:choice:mode:standard").unwrap();
        execute(&mut app, &mut canvas);
        let std_resp = app
            .operation
            .last_response
            .as_ref()
            .expect("Standard configure response present");
        assert_eq!(std_resp["mode"], serde_json::json!("Standard"));
        let std_lines = format_memory_budget_lines(std_resp, 8);
        assert!(
            std_lines.iter().any(|(t, _, _)| t.contains("Standard mode")),
            "{std_lines:?}"
        );
        assert!(
            std_lines.iter().all(|(t, _, _)| !t.trim_start().starts_with('{')),
            "{std_lines:?}"
        );

        // 2. Settings UI Tab 0 (Overview) & Tab 4 (Disc, Tape & Compute) & Tab 5 (All Settings):
        //    segmented Standard / Performance / YOLO controls work and have clean geometry.
        app.action("settings_page").unwrap();
        for tab in [0usize, 4, 5] {
            app.action(&format!("cfg:tab:{tab}")).unwrap();
            for &(w, h) in &[(1200, 750), (1600, 1100)] {
                let mut c = Canvas::new(w, h);
                app.draw(&mut c);
                super::ui_tests::assert_clean_hit_geometry(&app, w, h, &format!("yolo-settings-tab-{tab}-{w}x{h}"));
            }
        }
        app.action("cfg:tab:0").unwrap();
        app.draw(&mut canvas);
        for ctrl in [
            "cfg:set:memory_budget.mode:standard",
            "cfg:set:memory_budget.mode:performance",
            "cfg:set:memory_budget.mode:yolo",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == ctrl),
                "Settings Overview missing segmented control {ctrl}"
            );
        }

        // Click YOLO on Settings Overview -> persists studio.json and activates live YOLO budget.
        app.action("cfg:set:memory_budget.mode:yolo").unwrap();
        assert_eq!(
            app.studio_settings.get_text("memory_budget.mode").unwrap(),
            "yolo"
        );
        assert_eq!(
            crate::memory_budget::shared_status().mode,
            crate::memory_budget::ResourceMode::Yolo
        );
        assert_eq!(
            crate::memory_budget::shared_status().system_ceiling,
            crate::memory_budget::UNBOUNDED_CEILING
        );
        let disk = fs::read_to_string(data.path.join("studio.json")).unwrap();
        assert!(disk.contains("\"memory_budget.mode\":\"yolo\"") || disk.contains("\"yolo\""), "{disk}");

        // Search memory_budget.mode on Tab 4 (Disc, Tape & Compute): segmented control renders there too.
        app.action("cfg:tab:4").unwrap();
        app.action("cfg:search").unwrap();
        app.input("memory_budget.mode");
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "cfg:set:memory_budget.mode:yolo"));
        assert!(app.hits.iter().any(|h| h.action == "cfg:set:memory_budget.mode:standard"));

        // Switch back to Standard -> persists studio.json and restores 50% ceiling.
        app.action("cfg:set:memory_budget.mode:standard").unwrap();
        assert_eq!(
            app.studio_settings.get_text("memory_budget.mode").unwrap(),
            "standard"
        );
        let after = crate::memory_budget::shared_status();
        assert_eq!(after.mode, crate::memory_budget::ResourceMode::Standard);
        assert_eq!(after.system_ceiling, after.measured_system_total / 2);

        // Verify hardware_decode.* settings render on Tab 4 (Disc, Tape & Compute),
        // persist to studio.json, and sync live HardwareDecodeConfig.
        app.action("cfg:tab:4").unwrap();
        app.action("cfg:search").unwrap();
        app.input("hardware_decode.");
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "cfg:toggle:hardware_decode.av1_enabled"),
            "Settings Tab 4 must expose toggle for hardware_decode.av1_enabled"
        );
        app.action("cfg:toggle:hardware_decode.av1_enabled").unwrap();
        assert_eq!(
            app.studio_settings
                .get_bool("hardware_decode.av1_enabled")
                .unwrap(),
            false
        );
        assert!(
            !crate::media_pipeline::hardware_decode::hardware_decode_config().av1_enabled,
            "GUI toggle must update live HardwareDecodeConfig"
        );
        let disk_after_hw = fs::read_to_string(data.path.join("studio.json")).unwrap();
        assert!(
            disk_after_hw.contains("hardware_decode.av1_enabled"),
            "GUI toggle must persist hardware_decode.av1_enabled to studio.json: {disk_after_hw}"
        );
        app.action("cfg:toggle:hardware_decode.av1_enabled").unwrap();
        assert!(crate::media_pipeline::hardware_decode::hardware_decode_config().av1_enabled);
    }

    #[test]
    fn operations_gui_displays_error_on_invalid_memory_budget_numeric_input() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let _data = crate::overrides::TestDataDir::new("yolo-ui-invalid-numeric");
        let saved = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::overrides::clear_cli_overrides();
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // 1. Default action on Memory budget is status. Run status so last_response holds
        //    formatted success lines, then enter "abc" into visible ceiling_bytes without
        //    switching actions and click Run operation: stale success state must clear and
        //    the human-readable error must display.
        app.action("operations_page").unwrap();
        app.action("op:kind:memory_budget").unwrap();
        assert_eq!(app.operation.action, "status");
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "default status run must populate last_response"
        );
        let secondary_pixels = |c: &mut Canvas| -> usize {
            let stride = c.w as usize;
            let buf = c.data();
            let mut non_panel = 0usize;
            for y in 560usize..655 {
                for x in 48usize..1152 {
                    if (buf[y * stride + x] & 0x00ff_ffff) != PANEL {
                        non_panel += 1;
                    }
                }
            }
            non_panel
        };
        assert!(
            secondary_pixels(&mut canvas) > 0,
            "status success must render multi-line telemetry below row 0"
        );
        app.operation.preview = Some(PathBuf::from("/tmp/prior-preview.mp4"));

        app.action("op:field:ceiling_bytes").unwrap();
        app.input("abc");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);
        assert!(
            app.operation.last_response.is_none(),
            "invalid visible ceiling_bytes on status must clear stale last_response"
        );
        assert!(
            app.operation.preview.is_none(),
            "invalid visible ceiling_bytes on status must clear stale preview"
        );
        assert!(
            !app.hits.iter().any(|h| h.action == "op:preview"),
            "preview button must not remain after error"
        );
        assert_eq!(
            app.operation.result,
            "Error: ceiling_bytes must be a non-negative integer"
        );
        assert_eq!(
            secondary_pixels(&mut canvas),
            0,
            "stale status success lines must be wiped from the rendered canvas"
        );

        // Also check another visible numeric field while still on status.
        for _ in 0..8 {
            app.input("\u{8}");
        }
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        app.action("op:field:reserve_bytes").unwrap();
        app.input("xyz");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);
        assert!(app.operation.last_response.is_none());
        assert_eq!(
            app.operation.result,
            "Error: reserve_bytes must be a non-negative integer"
        );
        for _ in 0..8 {
            app.input("\u{8}");
        }

        // 2. Run a valid Memory budget ceiling operation so last_response holds a prior success,
        //    then replace ceiling_bytes with invalid text "abc" and click Run operation.
        app.action("op:action:ceiling").unwrap();
        app.action("op:field:ceiling_bytes").unwrap();
        app.input("1073741824");
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "valid ceiling run must populate last_response"
        );

        app.action("op:field:ceiling_bytes").unwrap();
        for _ in 0..16 {
            app.input("\u{8}");
        }
        app.input("abc");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);

        assert!(
            app.operation.last_response.is_none(),
            "invalid numeric input must clear the previous success response instead of leaving it on screen"
        );
        assert_eq!(
            app.operation.result,
            "Error: ceiling_bytes must be a non-negative integer"
        );

        // Restore a valid ceiling_bytes value and confirm switching to status still strips
        // valid non-status fields cleanly without failing.
        for _ in 0..8 {
            app.input("\u{8}");
        }
        app.input("1073741824");
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());

        // 3. Same guarantee for reserve_bytes = "xyz" on reserve action (and cross-field invalid
        //    input in visible system_bytes while on reserve).
        app.action("op:action:reserve").unwrap();
        app.action("op:field:reserve_bytes").unwrap();
        app.input("xyz");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);
        assert!(app.operation.last_response.is_none());
        assert_eq!(
            app.operation.result,
            "Error: reserve_bytes must be a non-negative integer"
        );
        for _ in 0..8 {
            app.input("\u{8}");
        }
        app.input("67108864");
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        app.action("op:field:system_bytes").unwrap();
        app.input("bad");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);
        assert!(app.operation.last_response.is_none());
        assert_eq!(
            app.operation.result,
            "Error: system_bytes must be a non-negative integer"
        );
        for _ in 0..8 {
            app.input("\u{8}");
        }

        // 4. Subsequent valid run recovers cleanly and displays the new success result.
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        assert!(!app.operation.result.starts_with("Error:"));
    }

    #[test]
    fn output_projector_actions_dispatch_and_carry_their_action() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("output-projector-ui");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:output_projector").unwrap();
        // The panel opens on the state of the projectors, not on a write.
        assert_eq!(app.operation.action, "status");
        app.draw(&mut canvas);
        for action in [
            "targets",
            "open",
            "render_frame",
            "configure",
            "close",
            "close_all",
            "status",
        ] {
            assert!(
                app.hits
                    .iter()
                    .any(|hit| hit.action == format!("op:action:{action}")),
                "the {action} button must be on the panel"
            );
            app.action(&format!("op:action:{action}"))
                .unwrap_or_else(|e| panic!("{action} must dispatch: {e}"));
            assert_eq!(app.operation.action, action);
            let payload: OperationValue =
                serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert_eq!(payload["action"], action, "{action} payload: {payload}");
        }
        // The real operation answers the status action and the panel shows it
        // as labeled lines rather than as raw JSON.
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        let response = app
            .operation
            .last_response
            .as_ref()
            .expect("the status action answers with a response");
        assert_eq!(response["action"], "status");
        let lines = format_output_projector_lines(response);
        assert!(
            lines.iter().any(|line| line.starts_with("Status:")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|line| line.starts_with("Setting:")),
            "{lines:?}"
        );
        assert!(lines
            .iter()
            .all(|line| !line.contains('{') && !line.contains('}')));
        // The result pane renders the same labeled lines.
        let (rendered, label) =
            operation_result_lines("output_projector", Some(response), "").expect("details");
        assert_eq!(label, "Details");
        assert!(rendered.iter().any(|line| line.starts_with("Status:")));
    }

    #[test]
    fn output_projector_payloads_pass_the_engine_field_gate() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("output-projector-gate");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:output_projector").unwrap();
        for action in [
            "targets",
            "open",
            "render_frame",
            "configure",
            "close",
            "close_all",
            "status",
        ] {
            app.action(&format!("op:action:{action}"))
                .unwrap_or_else(|e| panic!("{action} must dispatch: {e}"));
            let payload: OperationValue =
                serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            let fields = payload.as_object().expect("the payload is an object");
            // The engine refuses a request that names a field the action does
            // not accept, so every payload the panel sends has to pass the
            // same gate the request passes on its way to the operation.
            crate::output_projector::validate_request_fields(fields)
                .unwrap_or_else(|e| panic!("the {action} payload {payload} is refused: {e}"));
            assert_eq!(
                fields.get("action").and_then(|value| value.as_str()),
                Some(action)
            );
        }
        // A value the operator changes reaches the request as a typed field.
        app.action("op:action:render_frame").unwrap();
        app.action("op:field:output").unwrap();
        app.input("/tmp/frame.png");
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["output"], "/tmp/frame.png");
        crate::output_projector::validate_request_fields(
            payload.as_object().expect("the payload is an object"),
        )
        .unwrap_or_else(|e| panic!("the render_frame payload {payload} is refused: {e}"));
    }

    fn projector_field_keys(fields: &[&'static str]) -> Vec<String> {
        fields
            .iter()
            .map(|spec| spec.split(':').next().unwrap_or("").to_owned())
            .collect()
    }

    #[test]
    fn output_projector_open_panel_offers_the_fields_the_mode_honours() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("output-projector-open");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:output_projector").unwrap();
        app.action("op:action:open").unwrap();
        // The projector opens with the saved mode, so the panel shows that
        // mode and sends it.
        assert_eq!(app.operation.effective_projector_mode(), "fullscreen");
        let fullscreen = projector_field_keys(&app.operation.visible_fields());
        for field in ["mode", "source", "monitor", "style"] {
            assert!(fullscreen.contains(&field.to_owned()), "{fullscreen:?}");
        }
        for field in [
            "x",
            "y",
            "width",
            "height",
            "resizable",
            "source_path",
            "projector",
            "output",
        ] {
            assert!(
                !fullscreen.contains(&field.to_owned()),
                "a fullscreen projector takes no {field}: {fullscreen:?}"
            );
        }
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["mode"], "fullscreen");
        assert_eq!(payload["source"], "program");
        crate::output_projector::validate_request_fields(
            payload.as_object().expect("the payload is an object"),
        )
        .unwrap_or_else(|e| panic!("the open payload {payload} is refused: {e}"));

        // A windowed projector takes the geometry instead, and the panel
        // offers it.
        app.action("op:choice:mode:windowed").unwrap();
        assert_eq!(app.operation.effective_projector_mode(), "windowed");
        let windowed = projector_field_keys(&app.operation.visible_fields());
        for field in ["x", "y", "width", "height", "resizable"] {
            assert!(windowed.contains(&field.to_owned()), "{windowed:?}");
        }
        for field in ["monitor", "style", "source_path"] {
            assert!(
                !windowed.contains(&field.to_owned()),
                "a windowed projector takes no {field}: {windowed:?}"
            );
        }
        app.action("op:field:width").unwrap();
        app.input("1920");
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["mode"], "windowed");
        assert_eq!(payload["width"], 1920);
        crate::output_projector::validate_request_fields(
            payload.as_object().expect("the payload is an object"),
        )
        .unwrap_or_else(|e| panic!("the open payload {payload} is refused: {e}"));

        // A geometry typed for one mode is not carried into the other, so
        // the request the panel builds is one the projector can open.
        app.action("op:choice:mode:fullscreen").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["mode"], "fullscreen");
        assert!(payload.get("width").is_none(), "{payload}");
        crate::output_projector::validate_request_fields(
            payload.as_object().expect("the payload is an object"),
        )
        .unwrap_or_else(|e| panic!("the open payload {payload} is refused: {e}"));
    }

    #[test]
    fn output_projector_results_render_as_labeled_lines() {
        let session = serde_json::json!({
            "id": "projector-1",
            "mode": "fullscreen",
            "source": "program",
            "badge": "LIVE",
            "safe_guides": true,
            "monitor": 0,
            "style": "borderless",
            "x": 0,
            "y": 0,
            "width": 1920,
            "height": 1080,
            "always_on_top": true,
            "hide_cursor": false,
            "save_on_exit": false,
            "resizable": false,
            "aspect_locked": true,
            "monitor_live": true,
            "opened_ms": 1700000000000u64,
            "frames": 2,
            "last_frame": {
                "path": "/tmp/frame.png",
                "width": 1920,
                "height": 1080,
                "format": "png",
                "bytes": 2048,
                "rendered_ms": 1700000000100u64
            }
        });
        let settings = serde_json::json!({
            "default_mode": {"value": "fullscreen", "origin": "User"},
            "always_on_top": {"value": true, "origin": "BuiltInDefault"}
        });
        let cases: Vec<(&str, OperationValue, Vec<&str>)> = vec![
            (
                "targets",
                serde_json::json!({
                    "action": "targets",
                    "displays": [{
                        "index": 0,
                        "id": "DP-1",
                        "name": "Desk",
                        "x": 0,
                        "y": 0,
                        "width": 1920,
                        "height": 1080,
                        "primary": true
                    }],
                    "sources": ["program", "preview", "multiview"],
                    "scene_catalog": "loaded"
                }),
                vec![
                    "Targets:",
                    "Display 0:",
                    "Source: program",
                    "Scene catalog: loaded",
                ],
            ),
            (
                "open",
                serde_json::json!({
                    "action": "open",
                    "projector": session,
                    "active_projectors": 1,
                    "saved_layouts": 2
                }),
                vec![
                    "Opened a projector",
                    "Opened: projector-1",
                    "Geometry: 1920x1080 at 0,0",
                    "Monitor: 0",
                    "Flags:",
                    "Last frame:",
                ],
            ),
            (
                "render_frame",
                serde_json::json!({
                    "action": "render_frame",
                    "projector": "projector-1",
                    "source": "program",
                    "input": "preview pattern",
                    "width": 1920,
                    "height": 1080,
                    "format": "png",
                    "bytes": 2048,
                    "output": "/tmp/frame.png",
                    "framing": {
                        "mode": "exact",
                        "top": 0,
                        "bottom": 0,
                        "left": 0,
                        "right": 0
                    },
                    "safe_guides": true,
                    "badge": "LIVE",
                    "frames": 3,
                    "rendered_ms": 1700000000100u64
                }),
                vec![
                    "Rendered: 1920x1080 png",
                    "Projector: projector-1",
                    "Source: program",
                    "Input: preview pattern",
                    "Output: /tmp/frame.png",
                    "Framing: exact",
                    "Safe guides: on",
                    "Badge: LIVE",
                ],
            ),
            (
                "configure",
                serde_json::json!({
                    "action": "configure",
                    "settings": {"default_mode": "fullscreen", "always_on_top": true},
                    "saved": ["output_projector.default_mode", "output_projector.always_on_top"],
                    "defaults": settings
                }),
                vec![
                    "Configured: 2 setting(s) saved",
                    "Setting: default_mode = fullscreen",
                    "Saved key: output_projector.default_mode",
                ],
            ),
            (
                "close",
                serde_json::json!({
                    "action": "close",
                    "closed": session,
                    "active_projectors": 0,
                    "saved_layouts": 2
                }),
                vec![
                    "Closed a projector",
                    "Closed: projector-1",
                    "Geometry: 1920x1080 at 0,0",
                ],
            ),
            (
                "close_all",
                serde_json::json!({
                    "action": "close_all",
                    "closed": ["projector-1", "projector-2"],
                    "closed_count": 2,
                    "active_projectors": 0,
                    "saved_layouts": 1
                }),
                vec![
                    "Closed 2 projector(s)",
                    "Closed: projector-1",
                    "Closed: projector-2",
                ],
            ),
            (
                "status",
                serde_json::json!({
                    "action": "status",
                    "projectors": [session],
                    "saved_layouts": [session],
                    "settings": settings,
                    "active_count": 1,
                    "saved_layout_count": 1
                }),
                vec![
                    "Status: 1 active projector(s)",
                    "Active: projector-1",
                    "Saved layout: projector-1",
                    "Setting: default_mode = fullscreen (User)",
                ],
            ),
            (
                "error",
                serde_json::json!({"error": "no active projector; open one first"}),
                vec!["Error: no active projector; open one first"],
            ),
        ];
        for (action, response, expected) in cases {
            let lines = format_output_projector_lines(&response);
            assert!(lines.len() >= expected.len(), "{action} lines {lines:?}");
            for prefix in expected {
                assert!(
                    lines.iter().any(|line| line.starts_with(prefix)),
                    "{action} lines {lines:?} lack {prefix}"
                );
            }
            for line in &lines {
                assert!(
                    !line.contains('{'),
                    "{action} line carries raw JSON: {line}"
                );
                assert!(
                    !line.contains('}'),
                    "{action} line carries raw JSON: {line}"
                );
                assert!(
                    !line.contains('"'),
                    "{action} line carries raw JSON: {line}"
                );
            }
        }
    }

    #[test]
    fn output_projector_render_frame_panel_exposes_overwrite_toggle() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("output-projector-overwrite-ui");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:output_projector").unwrap();
        app.action("op:action:render_frame").unwrap();
        assert!(
            app.operation.visible_fields().contains(&"overwrite:bool"),
            "render_frame panel must expose overwrite:bool; got {:?}",
            app.operation.visible_fields()
        );
        app.action("op:toggle:overwrite").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().expect("render_frame payload")).unwrap();
        assert_eq!(payload["overwrite"], serde_json::json!(true));
        crate::output_projector::validate_request_fields(payload.as_object().unwrap())
            .expect("render_frame payload with overwrite must pass engine validation");
    }

    #[test]
    fn output_projector_settings_tab_monitor_index_stepper_clamps_to_live_display_bounds() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("output-projector-monitor-stepper");
        let mut app = App::new(start(true));

        let max_monitor =
            disc_library::projector_limits::live_display_count().saturating_sub(1) as i64;
        app.action(&format!(
            "cfg:set:output_projector.default_monitor:{max_monitor}"
        ))
        .expect("setting max live monitor index must succeed");
        app.action("cfg:inc:output_projector.default_monitor")
            .expect("clicking + at upper monitor bound must clamp cleanly instead of failing");
        assert_eq!(
            app.studio_settings
                .get_int("output_projector.default_monitor")
                .unwrap(),
            max_monitor,
            "monitor index + stepper must stay clamped at live display ceiling"
        );

        app.action("cfg:set:output_projector.default_monitor:0")
            .expect("setting monitor index 0 must succeed");
        app.action("cfg:dec:output_projector.default_monitor")
            .expect("clicking - at 0 must clamp cleanly");
        assert_eq!(
            app.studio_settings
                .get_int("output_projector.default_monitor")
                .unwrap(),
            0,
            "monitor index - stepper must stay clamped at 0"
        );

        let max_edge = disc_library::projector_limits::MAX_PICTURE_EDGE;
        app.action(&format!(
            "cfg:set:output_projector.default_window_width:{max_edge}"
        ))
        .expect("setting MAX_PICTURE_EDGE must succeed");
        app.action("cfg:inc:output_projector.default_window_width")
            .expect("clicking + at MAX_PICTURE_EDGE must clamp cleanly");
        assert_eq!(
            app.studio_settings
                .get_int("output_projector.default_window_width")
                .unwrap(),
            max_edge
        );

        // Explicit out-of-range writes are still strictly refused by the registry.
        assert!(
            app.action(&format!(
                "cfg:set:output_projector.default_monitor:{}",
                max_monitor + 1
            ))
            .is_err(),
            "explicit out-of-range monitor index must still be refused"
        );
    }

    #[test]
    fn audio_track_splitter_gui_filters_visible_fields_per_action() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("ats-gui-filter");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:audio_track_splitter").unwrap();

        // Default action is status: shows zero input fields.
        assert_eq!(app.operation.action, "status");
        assert!(
            app.operation.visible_fields().is_empty(),
            "status action should show no fields: {:?}",
            app.operation.visible_fields()
        );

        app.action("op:action:analyze").unwrap();
        let analyze_keys: Vec<&str> = app
            .operation
            .visible_fields()
            .into_iter()
            .map(|spec| spec.split(':').next().unwrap_or(""))
            .collect();
        assert!(analyze_keys.contains(&"input"));
        assert!(analyze_keys.contains(&"silence_threshold_db"));
        assert!(!analyze_keys.contains(&"output_dir"));
        assert!(!analyze_keys.contains(&"title"));

        app.action("op:action:split").unwrap();
        let split_keys: Vec<&str> = app
            .operation
            .visible_fields()
            .into_iter()
            .map(|spec| spec.split(':').next().unwrap_or(""))
            .collect();
        assert!(split_keys.contains(&"input"));
        assert!(split_keys.contains(&"output_dir"));
        assert!(split_keys.contains(&"output_format"));
        assert!(!split_keys.contains(&"title"));

        app.operation.field_page = 2;
        app.action("op:action:tag").unwrap();
        assert_eq!(app.operation.field_page, 0);
        let tag_keys: Vec<&str> = app
            .operation
            .visible_fields()
            .into_iter()
            .map(|spec| spec.split(':').next().unwrap_or(""))
            .collect();
        assert!(tag_keys.contains(&"input"));
        assert!(tag_keys.contains(&"output"));
        assert!(tag_keys.contains(&"title"));
        assert!(!tag_keys.contains(&"output_dir"));
        assert!(!tag_keys.contains(&"silence_threshold_db"));
    }

    #[test]
    fn audio_track_splitter_settings_tab_validates_dotted_keys_and_preserves_studio_json() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("ats-settings-tab-dotted");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // Valid dotted settings persist cleanly through the Settings tab UI.
        app.action("cfg:set:audio_track_splitter.silence_threshold_db:-46.0")
            .unwrap();
        app.action("cfg:set:audio_track_splitter.min_silence_seconds:0.5")
            .unwrap();
        app.action("cfg:set:audio_track_splitter.padding_ms:40")
            .unwrap();
        app.action("cfg:set:audio_track_splitter.output_format:flac")
            .unwrap();
        app.action("cfg:set:audio_track_splitter.name_template:{index:03} - {title}")
            .unwrap();
        app.action("cfg:set:audio_track_splitter.detect_fades:false")
            .unwrap();

        let studio_path = data.path.join("studio.json");
        let saved_bytes = fs::read(&studio_path).expect("studio.json persisted by Settings tab");

        // Invalid dotted settings via cfg:set: are refused without touching studio.json.
        for bad_action in [
            "cfg:set:audio_track_splitter.min_silence_seconds:50",
            "cfg:set:audio_track_splitter.min_silence_seconds:0",
            "cfg:set:audio_track_splitter.padding_ms:20000",
            "cfg:set:audio_track_splitter.padding_ms:-5",
            "cfg:set:audio_track_splitter.silence_threshold_db:-150",
            "cfg:set:audio_track_splitter.silence_threshold_db:1",
            "cfg:set:audio_track_splitter.output_format:mkv",
            "cfg:set:audio_track_splitter.output_format:ac3",
            "cfg:set:audio_track_splitter.name_template:{bad}",
            "cfg:set:audio_track_splitter.name_template:{index",
            "cfg:set:audio_track_splitter.name_template:{index:09}",
        ] {
            assert!(
                app.action(bad_action).is_err(),
                "Settings tab must refuse {bad_action}"
            );
            assert_eq!(
                fs::read(&studio_path).expect("studio.json readable"),
                saved_bytes,
                "Settings tab refusal for {bad_action} must leave studio.json unchanged"
            );
        }

        // Invalid dotted values typed into inline cfg:edit: are also refused without touching studio.json.
        for (key, bad_value) in [
            ("audio_track_splitter.min_silence_seconds", "50"),
            ("audio_track_splitter.padding_ms", "20000"),
            ("audio_track_splitter.silence_threshold_db", "-150"),
            ("audio_track_splitter.output_format", "mkv"),
            ("audio_track_splitter.name_template", "{bad}"),
        ] {
            app.action(&format!("cfg:edit:{key}")).unwrap();
            app.settings_editing = Some((key.to_owned(), bad_value.to_owned()));
            assert!(
                app.action(&format!("cfg:edit:{key}")).is_err(),
                "inline Settings tab edit must refuse {key}={bad_value}"
            );
            assert_eq!(
                fs::read(&studio_path).expect("studio.json readable"),
                saved_bytes,
                "inline Settings tab refusal for {key}={bad_value} must leave studio.json unchanged"
            );
        }

        // Cycling audio_track_splitter.output_format only visits valid OutputFormat options.
        for _ in 0..crate::audio_track_splitter::OUTPUT_FORMAT_CHOICES.len() {
            app.action("cfg:cycle:audio_track_splitter.output_format")
                .unwrap();
            let current = app
                .studio_settings
                .get_text("audio_track_splitter.output_format")
                .unwrap();
            crate::audio_track_splitter::stream::OutputFormat::from_option(&current)
                .unwrap_or_else(|e| panic!("cycled output_format {current:?} invalid: {e}"));
        }

        // Stepper buttons clamp cleanly at the validate_defaults boundaries.
        app.action("cfg:set:audio_track_splitter.padding_ms:10000")
            .unwrap();
        app.action("cfg:inc:audio_track_splitter.padding_ms")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_int("audio_track_splitter.padding_ms")
                .unwrap(),
            10_000
        );
        app.action("cfg:set:audio_track_splitter.min_silence_seconds:30")
            .unwrap();
        app.action("cfg:inc:audio_track_splitter.min_silence_seconds")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_float("audio_track_splitter.min_silence_seconds")
                .unwrap(),
            30.0
        );
        app.action("cfg:set:audio_track_splitter.silence_threshold_db:-120")
            .unwrap();
        app.action("cfg:dec:audio_track_splitter.silence_threshold_db")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_float("audio_track_splitter.silence_threshold_db")
                .unwrap(),
            -120.0
        );

        // Operations tab reflects dotted detect_fades=false and executes status cleanly.
        app.action("operations_page").unwrap();
        app.action("op:kind:audio_track_splitter").unwrap();
        assert!(!app.operation.effective_bool("detect_fades"));
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("audio_track_splitter status must succeed after Settings tab updates");
        assert_eq!(resp["action"], serde_json::json!("status"));
        assert_eq!(resp["defaults"]["padding_ms"], serde_json::json!(10_000));
        assert_eq!(resp["defaults"]["min_silence_seconds"], serde_json::json!(30.0));
        assert_eq!(
            resp["defaults"]["silence_threshold_db"],
            serde_json::json!(-120.0)
        );
        assert_eq!(resp["defaults"]["detect_fades"], serde_json::json!(false));
    }

    #[test]
    fn audio_track_splitter_gui_explicit_inputs_override_saved_defaults() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("ats-gui-explicit-precedence");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // Persist conflicting saved defaults (both whole-JSON and dotted keys).
        app.action("cfg:set:audio_track_splitter.detect_fades:false")
            .unwrap();
        app.action("cfg:set:audio_track_splitter.output_format:flac")
            .unwrap();

        // Synthesize a faded-pair WAV (2 tracks with detect_fades=true, 1 with false).
        let rate = 44_100.0f64;
        let mut samples = Vec::new();
        for i in 0..44_100usize {
            let v = (std::f64::consts::TAU * 440.0 * (i as f64 / rate)).sin() * 0.6;
            samples.push(v as f32);
        }
        let ramp = (0.2 * rate).round() as usize;
        let floor = (0.1 * rate).round() as usize;
        for i in 0..ramp {
            let amp = 0.6 - (0.6 - 0.025) * (i as f64 / (ramp - 1) as f64);
            let t = samples.len() as f64 / rate;
            samples.push(((std::f64::consts::TAU * 440.0 * t).sin() * amp) as f32);
        }
        for i in 0..floor {
            let amp = 0.025 - 0.005 * (i as f64 / (floor - 1) as f64);
            let t = samples.len() as f64 / rate;
            samples.push(((std::f64::consts::TAU * 440.0 * t).sin() * amp) as f32);
        }
        for i in 0..ramp {
            let amp = 0.025 + (0.6 - 0.025) * (i as f64 / (ramp - 1) as f64);
            let t = samples.len() as f64 / rate;
            samples.push(((std::f64::consts::TAU * 440.0 * t).sin() * amp) as f32);
        }
        for _ in 0..44_100usize {
            let t = samples.len() as f64 / rate;
            samples.push(((std::f64::consts::TAU * 440.0 * t).sin() * 0.6) as f32);
        }
        let mut pcm = crate::audio_track_splitter::audio_codecs::PcmTrack::new(44_100, 1, samples);
        pcm.bit_depth = 16;
        let wav_path = data.path.join("faded_gui.wav");
        fs::write(
            &wav_path,
            crate::audio_track_splitter::stream::write_wav(&pcm).unwrap(),
        )
        .unwrap();

        // 1. Analyze with explicit GUI detect_fades=true must beat persisted detect_fades=false.
        app.action("operations_page").unwrap();
        app.action("op:kind:audio_track_splitter").unwrap();
        app.action("op:action:analyze").unwrap();
        app.operation
            .fields
            .insert("input".into(), wav_path.display().to_string());
        app.operation
            .fields
            .insert("detect_fades".into(), "true".into());
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("GUI analyze response");
        assert_eq!(resp["action"], serde_json::json!("analyze"));
        assert_eq!(
            resp["track_count"],
            serde_json::json!(2),
            "explicit GUI detect_fades=true must override saved detect_fades=false: {resp}"
        );

        // 2. Split with explicit GUI output_format=ogg must beat persisted output_format=flac.
        let ogg_dir = data.path.join("gui-explicit-ogg");
        app.action("op:action:split").unwrap();
        app.operation
            .fields
            .insert("input".into(), wav_path.display().to_string());
        app.operation
            .fields
            .insert("output_dir".into(), ogg_dir.display().to_string());
        app.operation
            .fields
            .insert("output_format".into(), "ogg".into());
        app.operation
            .fields
            .insert("detect_fades".into(), "true".into());
        execute(&mut app, &mut canvas);
        let split_resp = app
            .operation
            .last_response
            .as_ref()
            .expect("GUI split response");
        assert_eq!(split_resp["action"], serde_json::json!("split"));
        assert_eq!(
            split_resp["output_format"],
            serde_json::json!("ogg"),
            "explicit GUI output_format=ogg must override saved output_format=flac: {split_resp}"
        );
        assert_eq!(split_resp["track_count"], serde_json::json!(2));

        // 3. Leaving output_format unset in GUI still inherits saved output_format=flac.
        let flac_dir = data.path.join("gui-saved-flac");
        app.operation.fields.remove("output_format");
        app.operation
            .fields
            .insert("output_dir".into(), flac_dir.display().to_string());
        execute(&mut app, &mut canvas);
        let default_resp = app
            .operation
            .last_response
            .as_ref()
            .expect("GUI default split response");
        assert_eq!(
            default_resp["output_format"],
            serde_json::json!("flac"),
            "omitted GUI output_format should inherit saved default: {default_resp}"
        );
    }

    #[test]
    fn restore_presets_formatter_covers_every_answer_shape() {
        let recipe = serde_json::json!({
            "block": 0,
            "denoise_luma": 0.35,
            "denoise_chroma": 0.5,
            "denoise_temporal": 0.5,
            "deband": 0.004,
            "sharpen": 0.0,
            "grain_preserved": true,
            "resampler": "bicubic",
            "field_policy": "progressive",
        });
        let registry_ai = serde_json::json!({
            "configured": 0,
            "enabled": false,
            "note": "AI is switched off",
            "provider": null,
            "vision_ready": false,
        });
        let asked_ai = serde_json::json!({
            "advised": false,
            "applied": [],
            "asked": false,
            "provider": null,
            "refused": null,
        });

        // list: one line per catalog entry, never raw JSON.
        let list = serde_json::json!({
            "count": 7,
            "presets": [
                {
                    "id": "film-grain",
                    "label": "Film grain",
                    "class": "film",
                    "source_height": 480,
                    "default_height": 1080,
                },
            ],
        });
        let lines = format_restore_presets_lines(&list);
        assert_eq!(lines[0], "Restoration presets: 7");
        assert!(
            lines
                .iter()
                .any(|l| l.contains("film-grain") && l.contains("Film grain") && l.contains("film material, 480 to 1080 lines")),
            "{lines:?}"
        );

        // status: the operation describes itself with its saved defaults.
        let status = serde_json::json!({
            "operation": "restore_presets",
            "actions": ["list", "show", "plan", "apply", "status"],
            "presets": 7,
            "containers": ["mp4", "hybrid_mp4", "fmp4", "mkv", "webm", "mov", "ts", "flv"],
            "defaults": {
                "default_preset": "film-grain",
                "default_preset_resolves": true,
                "target_height": 720,
                "ai_refine": false,
            },
            "ai": registry_ai,
        });
        let lines = format_restore_presets_lines(&status);
        assert!(lines.iter().any(|l| l == "Restore presets operation"), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("Actions: list, show, plan, apply, status")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("Presets: 7") && l.contains("containers: mp4")),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("Defaults: preset film-grain") && l.contains("720 lines") && l.contains("AI refine off")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l == "AI: AI is switched off"),
            "{lines:?}"
        );

        // status with a default the catalog does not carry says so.
        let dangling = serde_json::json!({
            "operation": "restore_presets",
            "actions": ["list"],
            "presets": 7,
            "containers": ["mp4"],
            "defaults": {
                "default_preset": "lost-preset",
                "default_preset_resolves": false,
                "target_height": 0,
                "ai_refine": false,
            },
            "ai": registry_ai,
        });
        let lines = format_restore_presets_lines(&dangling);
        assert!(
            lines
                .iter()
                .any(|l| l.contains("lost-preset (not in the catalog)") && l.contains("the preset's own")),
            "{lines:?}"
        );

        // show: the preset described in words.
        let mut show = serde_json::json!({
            "id": "film-grain",
            "label": "Film grain",
            "class": "film",
            "description": "Keeps the photographic grain of a film scan.",
            "source_height": 480,
            "default_height": 1080,
            "max_height": 2160,
            "recipe": recipe,
            "ai": registry_ai,
        });
        let lines = format_restore_presets_lines(&show);
        assert!(lines.iter().any(|l| l.starts_with("film-grain — Film grain")), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("Keeps the photographic grain")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("Class: film") && l.contains("source 480 lines")),
            "{lines:?}"
        );
        assert!(
            {
                // The recipe line wraps at the panel width, so read it across its wrapped lines.
                let joined = lines.join(" ");
                joined.contains("Recipe: block 0") && joined.contains("denoise 0.35 / 0.5 / 0.5") && joined.contains("grain preserved") && joined.contains("resampler bicubic") && joined.contains("fields progressive")
            },
            "{lines:?}"
        );
        // The peer-refined recipe names the peer and what it changed.
        show["ai"] = serde_json::json!({
            "advised": true,
            "applied": [{"name": "sharpen", "value": 0.2}],
            "asked": true,
            "provider": "peer-a",
            "refused": null,
        });
        let lines = format_restore_presets_lines(&show);
        assert!(
            lines.iter().any(|l| l == "AI: peer-a refined the recipe (sharpen=0.2)"),
            "{lines:?}"
        );

        // plan: the geometry and the recipe before anything is written.
        let plan = serde_json::json!({
            "id": "dvd-480-to-1080",
            "label": "DVD to HD",
            "plan": {"ow": 1440, "oh": 1080, "sw": 128, "sh": 96},
            "source": {"path": "s.mp4", "width": 128, "height": 96, "codec": "h264"},
            "recipe": recipe,
            "ai": asked_ai,
        });
        let lines = format_restore_presets_lines(&plan);
        assert!(lines.iter().any(|l| l.starts_with("Plan for dvd-480-to-1080")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Source: s.mp4") && l.contains("128x96 h264")), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("Geometry: 128x96 to 1440x1080")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l == "AI: off — the deterministic recipe is in charge"),
            "{lines:?}"
        );

        // apply: what was written, what carried, and the audit verdict.
        let apply = serde_json::json!({
            "preset": {"id": "film-grain", "label": "Film grain"},
            "source": {"path": "s.mp4", "width": 128, "height": 96, "codec": "h264"},
            "output": {
                "path": "o.mp4",
                "container": "mp4",
                "width": 128,
                "height": 96,
                "pictures": 25,
                "fps": [12800, 512],
                "bitrate_kbps": 5500,
            },
            "sound": {
                "tracks": 1,
                "carried": true,
                "sample_rate": 44100,
                "channels": 1,
                "samples": 46080,
            },
            "recipe": recipe,
            "ai": asked_ai,
            "audit": {"container": "mp4", "bytes": 37024, "clean": true, "findings": []},
        });
        let lines = format_restore_presets_lines(&apply);
        assert!(lines.iter().any(|l| l.starts_with("Restored film-grain — Film grain")), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("Output: o.mp4") && l.contains("mp4") && l.contains("25 picture(s) at 12800/512 fps")),
            "{lines:?}"
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("Sound: 1 track(s)") && l.contains("44100 Hz") && l.contains("46080 sample(s)")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.starts_with("Audit: mp4") && l.contains("clean")),
            "{lines:?}"
        );
        // A source without sound is reported as such, not silently skipped.
        let mut silent = apply.clone();
        silent["sound"] = serde_json::json!({"tracks": 0, "carried": false, "sample_rate": 0, "channels": 0, "samples": 0});
        silent["audit"]["clean"] = serde_json::json!(false);
        silent["audit"]["findings"] = serde_json::json!(["a finding"]);
        let lines = format_restore_presets_lines(&silent);
        assert!(
            lines.iter().any(|l| l.contains("Sound: 0 track(s) on the source, none carried")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("Audit: mp4") && l.contains("findings")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("a finding")), "{lines:?}");

        // Inline export carries a `presets` array and must format as Exported, not list.
        let inline_export = serde_json::json!({
            "action": "export",
            "count": 2,
            "presets": [{"id": "a"}, {"id": "b"}],
        });
        let export_lines = format_restore_presets_lines(&inline_export);
        assert_eq!(export_lines, vec!["Exported 2 preset(s)".to_owned()]);
    }

    #[test]
    fn restore_presets_panel_runs_the_operation_and_the_request_outranks_saved_settings() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("restore-presets-ui");

        // A real source the operation can decode, written by the product itself.
        let source = data.path.join("source.mp4");
        let options = crate::container_recording::ContainerEncodeOptions::basic_default(
            crate::container_recording::RecordingContainer::Mp4,
            64,
            48,
            (25, 1),
            256,
            None,
        );
        let mut sink = crate::container_recording::ContainerMediaSink::create(&source, options)
            .expect("the fixture sink is created");
        for _ in 0..3 {
            sink.push_bgra(&vec![128u8; 64 * 48 * 4]).expect("a frame is pushed");
        }
        sink.finish().expect("the fixture is finished");

        // Saved settings the settings dialog would leave behind.
        fs::write(
            data.path.join("studio.json"),
            serde_json::json!({
                "overrides": {
                    "restore_presets.default_preset": "tape-interlaced",
                    "restore_presets.target_height": 720,
                    "restore_presets.ai_refine": false,
                }
            })
            .to_string(),
        )
        .expect("the saved settings are written");

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:restore_presets").unwrap();
        app.draw(&mut canvas);

        // The panel carries the operation's actions and fields as controls.
        for action in ["op:action:list", "op:field:id", "op:field:source", "op:field:output"] {
            assert!(
                app.hits.iter().any(|h| h.action == action),
                "the panel is missing {action}"
            );
        }

        // list: no fields travel, the catalog answers in readable lines.
        app.action("op:action:list").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload, serde_json::json!({"action": "list"}));
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("list response present");
        let lines = format_restore_presets_lines(resp);
        assert!(
            lines.iter().any(|l| l.starts_with("Restoration presets: 7")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("film-grain")),
            "{lines:?}"
        );
        assert!(lines.iter().all(|l| !l.trim_start().starts_with('{')));

        // plan with only the source named: the saved settings fill the gaps.
        app.action("op:action:plan").unwrap();
        app.action("op:field:source").unwrap();
        app.input(source.to_str().unwrap());
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({"action": "plan", "source": source.to_str().unwrap()})
        );
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("plan response present");
        assert_eq!(resp["id"].as_str(), Some("tape-interlaced"));
        assert_eq!(resp["plan"]["oh"].as_u64(), Some(720));
        let lines = format_restore_presets_lines(resp);
        assert!(
            lines.iter().any(|l| l.starts_with("Plan for tape-interlaced")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("Geometry: 64x48 to 960x720")),
            "{lines:?}"
        );

        // The panel's own values outrank the saved settings.
        app.action("op:field:id").unwrap();
        app.input("film-grain");
        app.action("op:field:target_height").unwrap();
        app.input("2160");
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({
                "action": "plan",
                "source": source.to_str().unwrap(),
                "id": "film-grain",
                "target_height": 2160,
            })
        );
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("explicit plan response present");
        assert_eq!(resp["id"].as_str(), Some("film-grain"));
        assert_eq!(resp["plan"]["oh"].as_u64(), Some(2160));

        // show: the preset the panel names is described.
        app.action("op:action:show").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({"action": "show", "id": "film-grain"})
        );
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("show response present");
        let lines = format_restore_presets_lines(resp);
        assert!(
            lines.iter().any(|l| l.starts_with("film-grain — Film grain")),
            "{lines:?}"
        );

        // apply: the real file is written and reported in readable lines.
        let output = data.path.join("restored.mp4");
        app.action("op:action:apply").unwrap();
        app.action("op:field:output").unwrap();
        app.input(output.to_str().unwrap());
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            payload,
            serde_json::json!({
                "action": "apply",
                "source": source.to_str().unwrap(),
                "id": "film-grain",
                "target_height": 2160,
                "output": output.to_str().unwrap(),
            })
        );
        execute(&mut app, &mut canvas);
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("apply response present");
        assert!(output.is_file(), "the panel's apply wrote the file");
        assert_eq!(resp["preset"]["id"].as_str(), Some("film-grain"));
        assert_eq!(resp["output"]["container"].as_str(), Some("mp4"));
        let lines = format_restore_presets_lines(resp);
        assert!(
            lines.iter().any(|l| l.starts_with("Restored film-grain")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.starts_with("Audit: mp4") && l.contains("clean")),
            "{lines:?}"
        );
        assert!(lines.iter().all(|l| !l.trim_start().starts_with('{')));
        app.draw(&mut canvas);
        let path = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp/disc-library-restore-presets-ui.png");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, crate::snapshot_png::encode(1200, 750, canvas.data(), &[])).unwrap();

        // Invalid input after a successful run clears stale last_response and shows a clean Error line.
        assert!(app.operation.last_response.is_some());
        app.action("op:action:plan").unwrap();
        app.operation.fields.insert("target_height".into(), "not-a-number".into());
        app.action("op:execute").unwrap();
        assert!(
            app.operation.last_response.is_none(),
            "invalid payload must clear stale last_response"
        );
        assert!(
            app.operation.result.starts_with("Error: "),
            "invalid payload must produce Error line, got {:?}",
            app.operation.result
        );
        let (err_lines, label) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("restore_presets error renders structured Details lines");
        assert_eq!(label, "Details");
        assert!(err_lines.iter().any(|l| l.starts_with("Error: ")), "{err_lines:?}");
        assert!(err_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{err_lines:?}");

        // Execution failure (unknown preset) also leaves last_response cleared and renders an Error line.
        app.operation.fields.insert("target_height".into(), "".into());
        app.operation.id = "no-such-preset".into();
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_none(),
            "failed execution must keep last_response cleared"
        );
        assert!(
            app.operation.result.starts_with("Error: "),
            "failed execution must show Error line, got {:?}",
            app.operation.result
        );
        let (err_lines, label) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("restore_presets backend error renders structured Details lines");
        assert_eq!(label, "Details");
        assert!(
            err_lines.iter().any(|l| l.starts_with("Error: ") && l.contains("no-such-preset")),
            "{err_lines:?}"
        );
        assert!(err_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{err_lines:?}");
    }

    #[test]
    fn layout_scaling_operations_tab_formats_human_readable_lines_without_raw_json() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("layout-scaling-op-format");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:layout_scaling").unwrap();
        assert_eq!(
            app.operation.field("action"),
            "profile",
            "selecting layout_scaling must default action choice to profile"
        );

        // Operations declaration exposes screen_width and screen_height.
        let declared_fields = widget_list("layout_scaling", "fields");
        assert!(declared_fields.contains(&"screen_width:uint"), "{declared_fields:?}");
        assert!(declared_fields.contains(&"screen_height:uint"), "{declared_fields:?}");

        // 1. Profile action with pinned scale renders human-readable labels and zero raw JSON.
        app.action("op:choice:action:profile").unwrap();
        app.action("op:field:display_dpi").unwrap();
        app.input("144");
        app.action("op:field:scale_preference").unwrap();
        app.input("2");
        execute(&mut app, &mut canvas);
        assert!(
            !app.operation.result.contains('{'),
            "Operations tab result must never contain raw JSON: {}",
            app.operation.result
        );
        assert!(
            app.operation.result.contains("Display scale"),
            "{}",
            app.operation.result
        );
        let (lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("layout_scaling formats human-readable lines");
        assert!(lines.iter().any(|l| l.starts_with("Display scale profile")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Metrics (px):")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("Typography (px):")), "{lines:?}");
        assert!(lines.iter().all(|l| !l.contains('{') && !l.contains('}')), "{lines:?}");

        // 2. Fit-window action with screen_width/screen_height renders clean fit summary.
        app.action("op:choice:action:fit_window_to_screen").unwrap();
        app.action("op:field:screen_width").unwrap();
        app.input("1920");
        app.action("op:field:screen_height").unwrap();
        app.input("1080");
        execute(&mut app, &mut canvas);
        assert!(!app.operation.result.contains('{'), "{}", app.operation.result);
        let (fit_lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("fit_window_to_screen formats human-readable lines");
        assert!(fit_lines.iter().any(|l| l.contains("Fit window to screen")), "{fit_lines:?}");
        assert!(fit_lines.iter().any(|l| l.contains("Fitted:")), "{fit_lines:?}");
        assert!(fit_lines.iter().any(|l| l.contains("1920x1080")), "{fit_lines:?}");
        assert!(fit_lines.iter().all(|l| !l.contains('{')), "{fit_lines:?}");

        // 3. Focus-order action renders clean focus navigation lines.
        app.action("op:choice:action:focus_order").unwrap();
        execute(&mut app, &mut canvas);
        assert!(!app.operation.result.contains('{'), "{}", app.operation.result);
        let (focus_lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("focus_order formats human-readable lines");
        assert!(focus_lines.iter().any(|l| l.contains("Keyboard focus order")), "{focus_lines:?}");
        assert!(focus_lines.iter().any(|l| l.contains("Controls:")), "{focus_lines:?}");
        assert!(focus_lines.iter().all(|l| !l.contains('{')), "{focus_lines:?}");

        // 4. Restore-default-scale action renders clean lines.
        app.action("op:choice:action:restore_default_scale").unwrap();
        execute(&mut app, &mut canvas);
        assert!(!app.operation.result.contains('{'), "{}", app.operation.result);
        let (restore_lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("restore_default_scale formats human-readable lines");
        assert!(restore_lines.iter().any(|l| l.contains("Default scale restored")), "{restore_lines:?}");
        assert!(restore_lines.iter().all(|l| !l.contains('{')), "{restore_lines:?}");

        // 5. Out-of-range DPI fails cleanly in Operations GUI, clears stale last_response, and shows an Error line.
        app.action("op:choice:action:profile").unwrap();
        app.operation.fields.insert("display_dpi".into(), "600".into());
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_none());
        assert!(app.operation.result.starts_with("Error:"), "{}", app.operation.result);
        assert!(!app.operation.result.contains('{'), "{}", app.operation.result);
        let (err_lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("error renders cleanly");
        assert!(err_lines.iter().any(|l| l.starts_with("Error:")), "{err_lines:?}");

        // 6. Invalid field syntax (failing payload() before execution) also clears stale last_response and shows Error.
        app.operation.fields.insert("display_dpi".into(), "144".into());
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        app.operation.fields.insert("display_dpi".into(), "not-a-number".into());
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_none(),
            "stale last_response must be cleared on invalid input"
        );
        assert!(app.operation.result.starts_with("Error:"), "{}", app.operation.result);
        let (syntax_err_lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("payload parse error renders cleanly");
        assert!(
            syntax_err_lines.iter().any(|l| l.starts_with("Error:")),
            "{syntax_err_lines:?}"
        );
        assert!(
            syntax_err_lines.iter().all(|l| !l.starts_with("Display scale profile")),
            "stale profile must not be rendered on invalid input: {syntax_err_lines:?}"
        );
    }

    #[test]
    fn legacy_intake_actions_use_visible_fields_and_recover_on_the_same_panel() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("intake-panel");
        let path = data.path.join("capture.disctape");
        let order = crate::vhs_restore::FieldOrder::TopFieldFirst;
        let mut tape = crate::vhs_restore::Container::new(64, 64, order);
        tape.frames.push(crate::vhs_restore::Clip::new(64, 64, order));
        crate::vhs_restore::write_container(&path, &tape).unwrap();
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:legacy_intake").unwrap();
        app.action("op:field:source").unwrap();
        app.input(path.to_str().unwrap());
        assert_eq!(app.operation.action, "probe");
        execute(&mut app, &mut canvas);
        assert_eq!(app.operation.last_response.as_ref().unwrap()["family"], "disctape");
        app.action("op:action:inspect").unwrap();
        app.action("op:field:sources").unwrap();
        app.input(path.to_str().unwrap());
        app.action("op:field:workers").unwrap();
        app.input("2");
        let inspect_req: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(inspect_req["workers"], 2);
        execute(&mut app, &mut canvas);
        let batch = app.operation.last_response.as_ref().unwrap();
        assert_eq!(batch["sources"], 2);
        assert_eq!(batch["workers"], crate::memory_budget::host_cpu_cores().min(2));
        assert!(batch["resource_mode"].is_string());
        assert!(batch["files"][0]["demux"]["packet_list"].is_array());
        let batch_lines = format_legacy_intake_lines(batch);
        assert!(
            batch_lines.iter().any(|line| line.contains("worker")),
            "batch summary should display worker count: {batch_lines:?}"
        );
        for action in ["demux", "convert", "remux"] {
            app.action(&format!("op:action:{action}")).unwrap();
            let target = data.path.join(if action == "demux" { action.to_owned() } else { format!("{action}.mkv") });
            app.operation.output.clear();
            app.action("op:field:output").unwrap();
            app.input(target.to_str().unwrap());
            if action != "demux" {
                app.action("op:choice:container:mkv").unwrap();
            }
            if action == "convert" {
                // Populate a convert-only transcode option and verify switching to remux
                // hides and omits it so lossless stream copy never fails on stale fields.
                app.action("op:choice:video_codec:h264").unwrap();
            }
            if action == "remux" {
                // Verify large audio_resync_ms (> 600,000 ms) works end-to-end through the GUI.
                app.action("op:field:audio_resync_ms").unwrap();
                app.input("900000");
            }
            let request: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert!(request.get("sources").is_none());
            assert!(
                request.get("workers").is_none(),
                "{action} payload must omit batch-only workers field: {request}"
            );
            if action == "remux" {
                assert!(
                    request.get("video_codec").is_none(),
                    "remux payload must omit convert-only transcode fields: {request}"
                );
                assert_eq!(request["audio_resync_ms"], 900_000);
            }
            assert_eq!(request["action"], action);
            execute(&mut app, &mut canvas);
            assert!(target.exists(), "{}", app.operation.result);
            let answer = app.operation.last_response.as_ref().unwrap();
            assert_eq!(answer["action"], action);
            if action == "remux" {
                assert_eq!(answer["audio_resync_ms"], 900_000);
            }
            let lines = format_legacy_intake_lines(answer);
            assert!(lines.iter().any(|s| s.contains(if action == "demux" { "Demux" } else { "Output" })));
        }
        if let Some(image) = std::env::var_os("DISC_INTAKE_PANEL_IMAGE") {
            std::fs::write(image, crate::snapshot_png::encode(1200, 750, canvas.data(), &[])).unwrap();
        }
        // Reusing the destination must fail locally and clear the last result.
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_none());
        app.action("op:action:probe").unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some(), "{}", app.operation.result);
    }

    #[test]
    fn vhs_calibration_restore_intake_and_presets_format_human_readable_in_operations_tab() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("vhs-ops-panel");
        let tape_path = data.path.join("sample.disctape");
        let cal_out = data.path.join("calibrated.raw");
        let res_out = data.path.join("restored.disctape");
        let mut tape = crate::vhs_restore::Container::new(
            64,
            64,
            crate::vhs_restore::FieldOrder::TopFieldFirst,
        );
        tape.frames.clear();
        for f in 0..2 {
            let mut clip = crate::vhs_restore::Clip::new(
                64,
                64,
                crate::vhs_restore::FieldOrder::TopFieldFirst,
            );
            for y in 0..64 {
                for x in 0..64 {
                    clip.luma[y * 64 + x] = if (x / 16 + f) % 2 == 0 { 190 } else { 40 };
                }
            }
            tape.frames.push(clip);
        }
        crate::vhs_restore::write_container(&tape_path, &tape).unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();

        // 1. vhs_calibration with delay_limit > 64
        app.action("op:kind:vhs_calibration").unwrap();
        app.action("op:field:source").unwrap();
        app.input(tape_path.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(cal_out.to_str().unwrap());
        app.action("op:field:delay_limit").unwrap();
        app.input("80");
        execute(&mut app, &mut canvas);
        let report: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(report["chroma"]["delay_limit"], 80);
        let (lines, _) = operation_result_lines(
            "vhs_calibration",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("vhs_calibration formats human-readable lines");
        assert!(lines[0].starts_with("Calibrated 64x64"), "{lines:?}");
        assert!(
            lines.iter().all(|l| !l.contains('{') && !l.contains('}')),
            "{lines:?}"
        );

        // 2. vhs_restore (source stays populated across operation switches; replace output)
        // Also exercise the operations.dzv3 field_order choice `top_field_first`.
        app.action("op:kind:vhs_restore").unwrap();
        app.action("op:choice:field_order:top_field_first").unwrap();
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(res_out.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let res_report: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(res_report["field_order"], "top field first");
        let (lines, _) = operation_result_lines(
            "vhs_restore",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("vhs_restore formats human-readable lines");
        assert!(lines[0].starts_with("Restored 64x64"), "{lines:?}");
        assert!(
            lines.iter().all(|l| !l.contains('{') && !l.contains('}')),
            "{lines:?}"
        );

        // Numeric head_switch and numeric hum on Operations tab vhs_restore.
        let res_num_out = data.path.join("restored_numeric.disctape");
        app.action("op:kind:vhs_restore").unwrap();
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(res_num_out.to_str().unwrap());
        app.action("op:field:head_switch").unwrap();
        app.input("6");
        app.action("op:field:hum").unwrap();
        app.input("60");
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some() && res_num_out.exists(),
            "Operations tab vhs_restore must accept numeric head_switch and hum: {}",
            app.operation.result
        );
        // Out-of-bounds head_switch (9999999) in Operations tab must fail and clear last_response.
        app.operation.fields.remove("head_switch");
        app.action("op:field:head_switch").unwrap();
        app.input("9999999");
        app.action("op:execute").unwrap();
        assert!(
            app.operation.last_response.is_none()
                && app.operation.result.starts_with("Error:"),
            "Out-of-bounds head_switch must fail in Operations tab: {}",
            app.operation.result
        );
        app.operation.fields.remove("head_switch");
        app.operation.fields.remove("hum");

        // 3. legacy_intake (reuses populated source)
        app.action("op:kind:legacy_intake").unwrap();
        execute(&mut app, &mut canvas);
        let (lines, _) = operation_result_lines(
            "legacy_intake",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("legacy_intake formats human-readable lines");
        assert!(lines[0].starts_with("Legacy intake:"), "{lines:?}");
        assert!(
            lines.iter().all(|l| !l.contains('{') && !l.contains('}')),
            "{lines:?}"
        );

        // 4. restore_presets
        app.action("op:kind:restore_presets").unwrap();
        app.action("op:choice:preset:dvd-480-to-1080").unwrap();
        app.action("op:field:width").unwrap();
        app.input("720");
        app.action("op:field:height").unwrap();
        app.input("480");
        execute(&mut app, &mut canvas);
        let (lines, _) = operation_result_lines(
            "restore_presets",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("restore_presets formats human-readable lines");
        assert!(lines[0].starts_with("Plan dvd-480-to-1080"), "{lines:?}");
        assert!(
            lines.iter().all(|l| !l.contains('{') && !l.contains('}')),
            "{lines:?}"
        );
    }

    #[test]
    fn disc_mastering_gui_executes_real_mastering_and_reports_honest_burn_errors() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("disc-mastering-gui");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);
        let disc_idx = operation_names()
            .iter()
            .position(|&name| name == "disc_mastering")
            .expect("disc_mastering in operations");
        app.action(&format!("op:page:{}", disc_idx / 4)).unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:kind:disc_mastering"));
        app.action("op:kind:disc_mastering").unwrap();
        app.draw(&mut canvas);
        for action in [
            "op:action:master_iso",
            "op:action:append_session",
            "op:action:author_dvd",
            "op:action:author_bdmv",
            "op:action:author_cdda",
            "op:action:author_mp3_cd",
            "op:action:verify",
            "op:action:list_burners",
            "op:action:burn_disc",
            "op:action:burn_audio_cd",
        ] {
            assert!(app.hits.iter().any(|h| h.action == action), "missing {action}");
        }
        let sample = data.path.join("archive.txt");
        let iso_out = data.path.join("gui_master.iso");
        fs::write(&sample, b"GUI Disc Mastering E2E Payload\n").unwrap();
        for (key, val) in [
            ("source", sample.to_str().unwrap()),
            ("output", iso_out.to_str().unwrap()),
            ("volume_label", "GUI_MASTER"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(val);
        }
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.progress.is_some(),
            "live progress must be reported during disc mastering"
        );
        let receipt: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(receipt["verified"], true);
        assert_eq!(receipt["filesystem"], "iso9660_udf");
        assert!(iso_out.is_file());
        let verified = crate::disc_mastering::iso_udf::verify_iso_image(&iso_out).unwrap();
        assert!(verified.verified);
        assert!(verified.has_iso9660_pvd && verified.has_udf_avdp);

        app.action("op:action:list_burners").unwrap();
        execute(&mut app, &mut canvas);
        let burners: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert!(burners["burners"].is_array());

        app.action("op:action:burn_disc").unwrap();
        app.action("op:field:image").unwrap();
        app.input(iso_out.to_str().unwrap());
        app.action("op:field:device").unwrap();
        app.input("/dev/nonexistent-optical-gui");
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.result.starts_with("Error:")
                && app.operation.result.contains("does not exist"),
            "unexpected GUI burn status: {}",
            app.operation.result
        );

        // Verify stale `last_response` and `progress` are cleared BEFORE `payload()` early return
        // when invalid numeric input is entered after a successful operation!
        app.action("op:action:list_burners").unwrap();
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        assert!(app.operation.progress.is_some());

        app.action("op:action:burn_disc").unwrap();
        app.action("op:field:write_speed").unwrap();
        app.input("-5");
        app.action("op:execute").unwrap();
        assert!(
            app.operation.last_response.is_none(),
            "stale last_response must be cleared before payload() early return"
        );
        assert!(
            app.operation.progress.is_none(),
            "stale progress must be cleared before payload() early return"
        );
        assert!(
            app.operation.result.starts_with("Error:")
                && app.operation.result.contains("write_speed"),
            "expected write_speed validation Error, got: {}",
            app.operation.result
        );
        app.draw(&mut canvas);

        // Also verify out-of-range u32 wrap attempt (4294967297) is rejected in GUI execution!
        app.operation.fields.insert("write_speed".into(), "4294967297".into());
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_none());
        assert!(
            app.operation.result.starts_with("Error:")
                && app.operation.result.contains("write_speed"),
            "expected 4294967297 rejection in GUI, got: {}",
            app.operation.result
        );
    }

    #[test]
    fn pinned_scale_on_qhd_screen_preserves_full_header_ready_badge_and_multiline_results() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("layout-scaling-pinned-qhd-ui");
        let mut app = App::new(start(true));
        app.studio_settings
            .set_user(
                "layout.scale_preference",
                crate::settings_registry::SettingValue::Text("2".into()),
            )
            .unwrap();
        app.studio_settings
            .set_user(
                "layout.display_dpi",
                crate::settings_registry::SettingValue::Float(144.0),
            )
            .unwrap();

        let target = app.layout_target();
        let (fitted_w, fitted_h) = target.fitted_window_size(2560, 1440);
        assert_eq!((fitted_w, fitted_h), (2150, 1344));
        let eff_scale = target.effective_scale_for_client(fitted_w, fitted_h);
        let logical_w = (fitted_w as f32 / eff_scale + 1e-4) as i32;
        let logical_h = (fitted_h as f32 / eff_scale + 1e-4) as i32;
        assert!(
            logical_w >= 1200 && logical_h >= 750,
            "pinned 2.0 on 2560x1440 must preserve full >=1200x750 design layout, got {logical_w}x{logical_h} at scale {eff_scale}"
        );

        let mut canvas = Canvas::new_scaled(fitted_w as i32, fitted_h as i32, eff_scale);
        app.action("operations_page").unwrap();
        app.action("op:kind:layout_scaling").unwrap();
        app.draw(&mut canvas);

        // Header buttons have full non-truncating widths and zero hit-target overlaps.
        for (action, min_logical_w) in [
            ("disc_log", 70),
            ("connections", 92),
            ("destination", 96),
            ("capmode:standard", 110),
            ("capmode:professional", 140),
        ] {
            let hit = app
                .hits
                .iter()
                .find(|h| h.action == action)
                .unwrap_or_else(|| panic!("missing header control {action}"));
            assert!(
                hit.w >= min_logical_w,
                "header control {action} too narrow ({} < {min_logical_w})",
                hit.w
            );
        }
        let mode_basic = app
            .hits
            .iter()
            .find(|h| h.action == "capmode:standard")
            .unwrap();
        assert!(
            mode_basic.x > 646,
            "mode switcher left edge ({}) must leave room (>646) for the READY status indicator",
            mode_basic.x
        );
        for (i, a) in app.hits.iter().enumerate() {
            for b in app.hits.iter().skip(i + 1) {
                let overlap =
                    a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
                assert!(
                    !overlap,
                    "controls {:?} and {:?} overlap at pinned 2.0 on 2560x1440",
                    a.action,
                    b.action
                );
            }
        }

        // Running Display scale profile on Operations renders multiple lines without 1-line clipping.
        execute(&mut app, &mut canvas);
        let (lines, _) = operation_result_lines(
            "layout_scaling",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("formatted lines");
        assert!(lines.len() >= 4, "{lines:?}");
    }

    #[test]
    fn op_execute_validation_error_clears_stale_last_response_and_displays_error() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("op-execute-clears-stale-response");
        let tape_path = data.path.join("sample.disctape");
        let mp4_out = data.path.join("restored.mp4");
        let mut tape = crate::vhs_restore::Container::new(
            64,
            64,
            crate::vhs_restore::FieldOrder::TopFieldFirst,
        );
        tape.frames.clear();
        for f in 0..2 {
            let mut clip = crate::vhs_restore::Clip::new(
                64,
                64,
                crate::vhs_restore::FieldOrder::TopFieldFirst,
            );
            for y in 0..64 {
                for x in 0..64 {
                    clip.luma[y * 64 + x] = if (x / 16 + f) % 2 == 0 { 190 } else { 40 };
                }
            }
            tape.frames.push(clip);
        }
        crate::vhs_restore::write_container(&tape_path, &tape).unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:vhs_restore").unwrap();
        app.action("op:field:source").unwrap();
        app.input(tape_path.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(mp4_out.to_str().unwrap());
        execute(&mut app, &mut canvas);

        assert!(
            app.operation.last_response.is_some(),
            "valid Tape restoration must populate last_response"
        );
        assert!(
            app.operation.preview.is_some(),
            "MP4 Tape restoration must populate preview"
        );
        let (ok_lines, _) = operation_result_lines(
            "vhs_restore",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("prior success formats Restored lines");
        assert!(ok_lines[0].starts_with("Restored 64x64"), "{ok_lines:?}");
        app.draw(&mut canvas);
        let success_pixels = canvas.data().to_vec();

        // Enter invalid `luma = abc` and click Run (`op:execute`).
        app.action("op:field:luma").unwrap();
        app.input("abc");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);

        assert!(
            app.operation.last_response.is_none(),
            "op:execute payload error must clear stale last_response"
        );
        assert!(
            app.operation.preview.is_none(),
            "op:execute payload error must clear stale preview"
        );
        assert_eq!(app.operation.result, "Error: luma must be a number");
        let (err_lines, _) = operation_result_lines(
            "vhs_restore",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("validation error formats Error line");
        assert_eq!(err_lines, vec!["Error: luma must be a number".to_owned()]);
        assert_ne!(
            canvas.data(),
            success_pixels.as_slice(),
            "rendered canvas must update from stale success output to the validation error"
        );

        // Default action on memory_budget (`status`) must also reject `abc` in visible
        // numeric fields and clear `last_response = None`.
        app.action("op:kind:memory_budget").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "memory_budget status populates last_response"
        );
        app.action("op:field:ceiling_bytes").unwrap();
        app.input("abc");
        app.action("op:execute").unwrap();
        assert!(
            app.operation.last_response.is_none(),
            "default action with invalid numeric input must clear last_response"
        );
        assert_eq!(
            app.operation.result,
            "Error: ceiling_bytes must be a non-negative integer"
        );

        // Non-default sub-action on memory_budget (`configure` / `reserve`) clears `last_response`.
        app.operation.fields.remove("ceiling_bytes");
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        app.action("op:action:reserve").unwrap();
        app.action("op:field:reserve_bytes").unwrap();
        app.input("abc");
        app.action("op:execute").unwrap();
        assert!(
            app.operation.last_response.is_none(),
            "non-default sub-action with invalid numeric input must clear last_response"
        );
        assert_eq!(
            app.operation.result,
            "Error: reserve_bytes must be a non-negative integer"
        );

        // Non-default action buttons `op:step` and `op:row` must also clear `last_response` on `abc`.
        app.action("op:kind:time_remap").unwrap();
        app.operation.last_response = Some(serde_json::json!({"ok": true}));
        app.action("op:field:refinements").unwrap();
        app.input("abc");
        assert!(app.action("op:step").is_err());
        assert!(
            app.operation.last_response.is_none(),
            "op:step invalid numeric input must clear last_response"
        );
        assert_eq!(
            app.operation.result,
            "Error: refinements must be a non-negative integer"
        );

        app.operation.fields.remove("refinements");
        app.operation.last_response = Some(serde_json::json!({"ok": true}));
        app.action("op:list:speed_points").unwrap();
        app.action("op:cell:at_seconds").unwrap();
        app.input("abc");
        assert!(app.action("op:row").is_err());
        assert!(
            app.operation.last_response.is_none(),
            "op:row invalid numeric input must clear last_response"
        );
        assert_eq!(app.operation.result, "Error: Invalid at_seconds");
    }

    #[test]
    fn streaming_outputs_operations_tab_formats_labeled_lines_filters_rows_and_validates_inputs() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let _data = crate::overrides::TestDataDir::new("streaming-outputs-ops-tab");

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);

        let index = operation_names()
            .iter()
            .position(|name| *name == "streaming_outputs")
            .expect("streaming_outputs listed in Operations");
        let target_page = index / 4;
        for step in 1..=target_page {
            app.action(&format!("op:page:{step}")).unwrap();
        }
        app.action("op:kind:streaming_outputs").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.kind, "streaming_outputs");
        assert_eq!(app.operation.action, "list");

        for expected in [
            "op:action:add",
            "op:action:remove",
            "op:action:list",
            "op:action:status",
            "op:action:fanout",
            "op:action:rate_step",
            "op:action:reconnect",
            "op:action:record_template",
            "op:action:vcam",
            "op:action:hotkey",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == expected),
                "missing streaming_outputs action button {expected}"
            );
        }
        for forbidden in ["op:role:caller", "op:role:listener", "op:role:rendezvous"] {
            assert!(
                !app.hits.iter().any(|h| h.action == forbidden),
                "stale transport_srt button {forbidden} still visible on streaming_outputs"
            );
        }

        let assert_clean_lines = |app: &App, label: &str| -> Vec<String> {
            assert!(
                !app.operation.result.trim_start().starts_with('{'),
                "{label}: raw JSON leaked into app.operation.result: {}",
                app.operation.result
            );
            let (lines, _) = operation_result_lines(
                "streaming_outputs",
                app.operation.last_response.as_ref(),
                &app.operation.result,
            )
            .unwrap_or_else(|| panic!("{label}: streaming_outputs must render formatted lines"));
            assert!(!lines.is_empty(), "{label}: empty lines");
            for line in &lines {
                assert!(
                    !line.trim_start().starts_with('{'),
                    "{label}: raw JSON line {line:?}"
                );
                assert!(line.chars().count() <= 108, "{label}: unwrapped line {line:?}");
            }
            lines
        };

        // 1. Default list action formats clean empty-state line.
        execute(&mut app, &mut canvas);
        let list_lines = assert_clean_lines(&app, "empty list");
        assert_eq!(list_lines[0], "No destinations held");

        // 2. Spin up a real RFC 9725 loopback WHIP server (HTTP chunked SDP +
        //    UDP ICE/STUN + DTLS 1.2 use_srtp + SRTP + DELETE teardown).
        let secret = "sk_gui_secret_44c9";
        let (whip_port, server_thread) =
            crate::screen_capture::studio::whip::spawn_test_whip_loopback_server(2, true);

        // 3. Add destination via segmented protocol choice + masked stream_key field.
        app.action("op:action:add").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:choice:protocol:whip"));
        assert!(
            app.hits.iter().any(|h| h.action == "op:choice:protocol:rist"),
            "streaming_outputs Operations tab must offer segmented RIST protocol button"
        );
        app.action("op:choice:protocol:whip").unwrap();
        app.action("op:field:id").unwrap();
        app.input("stage");
        app.action("op:field:name").unwrap();
        app.input("Stage feed");
        app.action("op:field:url").unwrap();
        app.input(&format!("whip://127.0.0.1:{whip_port}/whip"));
        app.action("op:field:stream_key").unwrap();
        app.input(secret);
        app.action("op:field:width").unwrap();
        app.input("64");
        app.action("op:field:height").unwrap();
        app.input("48");
        app.draw(&mut canvas);
        let key_btn = app
            .hits
            .iter()
            .find(|h| h.action == "op:field:stream_key")
            .expect("stream_key field rendered");
        assert!(
            !app.operation.field("stream_key").is_empty() && key_btn.w > 0,
            "stream_key holds secret in state while masked on canvas"
        );
        execute(&mut app, &mut canvas);
        let add_lines = assert_clean_lines(&app, "add");
        assert!(add_lines[0].starts_with("Destination held:"));
        assert!(add_lines.iter().all(|l| !l.contains(secret)));
        assert!(!app.operation.result.contains(secret));

        // 4. Fan-out 2 frames over the real loopback WHIP socket.
        app.action("op:action:fanout").unwrap();
        app.draw(&mut canvas);
        app.action("op:field:frames").unwrap();
        app.input("2");
        execute(&mut app, &mut canvas);
        let fanout_lines = assert_clean_lines(&app, "fanout");
        assert!(
            fanout_lines[0].starts_with("Fan-out: 2 pictures  ·  2 delivered"),
            "fan-out lines {fanout_lines:?} from {}",
            app.operation.result
        );
        let (whip_auth, whip_rtp_count, whip_deleted) = server_thread.join().unwrap();
        assert_eq!(whip_auth, format!("Bearer {secret}"));
        assert!(whip_rtp_count >= 2, "RFC 9725 WHIP server must decrypt >=2 SRTP packets, got {whip_rtp_count}");
        assert!(whip_deleted, "RFC 9725 WHIP server must receive DELETE teardown");
        // Verify studio.json on disk never holds the plaintext stream key!
        let studio_on_disk =
            std::fs::read_to_string(crate::queue::home().join("studio.json")).unwrap_or_default();
        assert!(
            !studio_on_disk.contains(secret),
            "studio.json must never store plaintext stream_key"
        );

        // 5. Vcam list rows do not leak into status/list payloads when switching actions.
        app.action("op:action:vcam").unwrap();
        app.draw(&mut canvas);
        app.action("op:list:supported_formats").unwrap();
        app.draw(&mut canvas);
        app.action("op:cell:format").unwrap();
        app.input("rgba");
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        execute(&mut app, &mut canvas);
        let vcam_lines = assert_clean_lines(&app, "vcam");
        assert!(vcam_lines[0].starts_with("Camera:"));

        app.action("op:action:status").unwrap();
        app.operation.id.clear();
        execute(&mut app, &mut canvas);
        let status_lines = assert_clean_lines(&app, "status");
        assert!(status_lines[0].contains("destinations held"));

        // 6. Invalid numeric input clears prior success and renders clean Error line.
        app.action("op:action:rate_step").unwrap();
        app.draw(&mut canvas);
        app.action("op:field:rtt_ms").unwrap();
        app.input("-5");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);
        assert!(app.operation.last_response.is_none());
        assert_eq!(
            app.operation.result,
            "Error: rtt_ms must be a non-negative integer"
        );
        let err_lines = assert_clean_lines(&app, "invalid rtt_ms");
        assert_eq!(err_lines[0], "Error: rtt_ms must be a non-negative integer");
    }

    #[test]
    fn live_chapter_markers_operations_panel_payloads_and_formatter_match_backend() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("lcm-op-panel");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();
        app.action("op:kind:live_chapter_markers").unwrap();

        // Pause and resume actions must be selectable in Operations UI.
        app.action("op:action:pause").unwrap();
        let pause_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(pause_payload, serde_json::json!({"action": "pause"}));
        app.action("op:action:resume").unwrap();
        let resume_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(resume_payload, serde_json::json!({"action": "resume"}));

        // add_marker must emit label without rejected at_ms.
        app.action("op:action:add_marker").unwrap();
        app.action("op:field:label").unwrap();
        app.input("Scene One");
        let add_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(add_payload["action"], "add_marker");
        assert_eq!(add_payload["label"], "Scene One");
        assert!(add_payload.get("at_ms").is_none());

        // embed_chapters must emit `markers` (with id, at_ms, label), never `chapters`.
        app.action("op:action:embed_chapters").unwrap();
        app.action("op:field:source").unwrap();
        app.input("/tmp/in.mp4");
        app.action("op:field:output").unwrap();
        app.input("/tmp/out.mp4");
        app.action("op:list:markers").unwrap();
        for (cell, val) in [("at_ms", "500"), ("label", "Opening")] {
            app.action(&format!("op:cell:{cell}")).unwrap();
            app.input(val);
        }
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        let embed_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert!(embed_payload.get("chapters").is_none());
        assert_eq!(embed_payload["markers"][0]["id"], 1);
        assert_eq!(embed_payload["markers"][0]["at_ms"], 500);
        assert_eq!(embed_payload["markers"][0]["label"], "Opening");

        // Switching to status/add_marker must not leak `markers` rows into other actions.
        app.action("op:action:status").unwrap();
        let status_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(status_payload, serde_json::json!({"action": "status"}));

        // recover supports directory + finalize bool.
        app.action("op:action:recover").unwrap();
        app.action("op:field:directory").unwrap();
        app.input("/tmp/captures");
        app.action("op:toggle:finalize").unwrap();
        let recover_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(recover_payload["directory"], "/tmp/captures");
        assert_eq!(recover_payload["finalize"], true);

        // Formatter must read real backend response shapes (nested `marker`,
        // `recordings`, `finalized`, `pause`/`resume`).
        let added_lines = format_live_chapter_marker_lines(&serde_json::json!({
            "action": "add_marker",
            "marker": {"id": 3, "at_ms": 4500, "label": "Act One"},
            "marker_count": 3
        }));
        assert!(
            added_lines.iter().any(|l| l.contains("#3") && l.contains("Act One") && l.contains("00:00:04")),
            "unexpected add_marker lines: {added_lines:?}"
        );
        let rec_list_lines = format_live_chapter_marker_lines(&serde_json::json!({
            "directory": "/tmp/captures",
            "recordings": [{"recording": "/tmp/captures/a.mp4", "marker_count": 2, "media_present": true}]
        }));
        assert!(
            rec_list_lines.iter().any(|l| l.contains("a.mp4") && l.contains("2")),
            "unexpected recover(list) lines: {rec_list_lines:?}"
        );
        let rec_fin_lines = format_live_chapter_marker_lines(&serde_json::json!({
            "directory": "/tmp/captures",
            "unfinished": 1,
            "finalized": [{"recording": "/tmp/captures/a.mp4", "chapters": 2, "duration_ms": 5000}]
        }));
        assert!(
            rec_fin_lines.iter().any(|l| l.contains("a.mp4") && l.contains("2")),
            "unexpected recover(finalize) lines: {rec_fin_lines:?}"
        );
        let pause_lines = format_live_chapter_marker_lines(&serde_json::json!({
            "action": "pause",
            "paused_ms": 1200
        }));
        assert!(
            pause_lines.iter().any(|l| l.to_ascii_lowercase().contains("paused")),
            "unexpected pause lines: {pause_lines:?}"
        );

        // hotkey_macros panel must also support chapter_marker and split.
        app.action("op:kind:hotkey_macros").unwrap();
        app.action("op:field:stroke").unwrap();
        app.input("Ctrl+Shift+C");
        app.action("op:choice:shortcut:chapter_marker").unwrap();
        let hk_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(hk_payload["bindings"]["Ctrl+Shift+C"]["kind"], "add_chapter_marker");
    }

    #[test]
    fn stream_health_operations_panel_payloads_and_formatter_match_backend() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("stream-health-op-panel");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();

        assert!(
            operation_names().contains(&"stream_health"),
            "stream_health must be listed in Operations"
        );
        app.action("op:kind:stream_health").unwrap();
        assert_eq!(app.operation.kind, "stream_health");
        assert_eq!(app.operation.action, "status");

        // Every action the .dzv3 declaration names must be reachable from the
        // panel, and every action the panel offers must be one the declaration
        // names. The two surfaces are the same list, not two lists.
        let declared: Vec<String> = operation_widget()["controls"]["stream_health"]["actions"]
            .as_array()
            .expect("stream_health actions")
            .iter()
            .filter_map(OperationValue::as_str)
            .map(str::to_owned)
            .collect();
        assert!(!declared.is_empty());
        for action in &declared {
            app.action(&format!("op:action:{action}")).unwrap();
            assert_eq!(app.operation.action, action.as_str());
            let payload: OperationValue =
                serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert_eq!(payload["action"], action.as_str());
        }

        // Each action reads its own fields. The panel shows and sends exactly
        // the set the engine accepts for that action, and nothing another
        // action's fields leak across the switch.
        let expect_fields = |app: &App, action: &str, expected: &[&str]| {
            let shown: Vec<&str> = app
                .operation
                .visible_fields()
                .iter()
                .filter_map(|spec| spec.split(':').next())
                .collect();
            assert_eq!(
                shown, expected,
                "stream_health/{action} shows the wrong fields"
            );
        };
        app.action("op:action:status").unwrap();
        expect_fields(&app, "status", &["destination"]);
        app.action("op:action:watch").unwrap();
        expect_fields(
            &app,
            "watch",
            &[
                "destination",
                "protocol",
                "url",
                "rungs",
                "rungs_per_step",
                "ring_capacity",
                "decision_capacity",
            ],
        );
        app.action("op:field:destination").unwrap();
        app.input("stage");
        app.action("op:choice:protocol:srt").unwrap();
        app.action("op:field:url").unwrap();
        app.input("srt://127.0.0.1:9000");
        let watch_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            watch_payload,
            serde_json::json!({
                "action": "watch",
                "destination": "stage",
                "protocol": "srt",
                "url": "srt://127.0.0.1:9000"
            })
        );
        app.action("op:action:ladder").unwrap();
        expect_fields(
            &app,
            "ladder",
            &["destination", "rungs", "rungs_per_step", "decision_capacity"],
        );
        app.action("op:field:rungs_per_step").unwrap();
        app.input("2");
        app.action("op:field:decision_capacity").unwrap();
        app.input("120");
        let ladder_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            ladder_payload,
            serde_json::json!({
                "action": "ladder",
                "destination": "stage",
                "rungs_per_step": 2,
                "decision_capacity": 120
            })
        );
        app.action("op:action:sample").unwrap();
        expect_fields(
            &app,
            "sample",
            &[
                "destination",
                "rtt_ms",
                "jitter_ms",
                "packet_loss_percent",
                "bitrate_kbps",
                "dropped_frames",
                "send_buffer_percent",
                "frames_sent",
                "bytes_sent",
                "recorded_at_ms",
            ],
        );
        app.action("op:action:thresholds").unwrap();
        expect_fields(
            &app,
            "thresholds",
            &[
                "destination",
                "rtt_step_down_ms",
                "rtt_step_up_ms",
                "jitter_step_down_ms",
                "jitter_step_up_ms",
                "packet_loss_step_down_percent",
                "packet_loss_step_up_percent",
                "dropped_frames_step_down",
                "dropped_frames_step_up",
                "send_buffer_step_down_percent",
                "send_buffer_step_up_percent",
                "stable_samples_before_step_up",
            ],
        );
        app.action("op:action:evaluate").unwrap();
        expect_fields(&app, "evaluate", &["destination", "window"]);

        // The formatter must read the real backend response shapes and never
        // leak raw JSON or an unwrapped line into the panel.
        let assert_clean = |lines: Vec<String>, label: &str| {
            assert!(!lines.is_empty(), "{label}: the formatter produced no lines");
            for line in &lines {
                assert!(
                    !line.trim_start().starts_with('{'),
                    "{label}: raw JSON line {line:?}"
                );
                assert!(line.chars().count() <= 108, "{label}: unwrapped line {line:?}");
            }
        };

        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "status",
                "destinations": [],
                "destination_count": 0,
                "ring_capacity": 240,
                "uncapped": false,
                "thresholds": crate::stream_health::AbrThresholds::default().to_json()
            })),
            "status with no destination",
        );
        let one_dest_lines = format_stream_health_lines(&serde_json::json!({
            "action": "status",
            "destinations": [{
                "name": "stage",
                "protocol": "srt",
                "url": "srt://127.0.0.1:9000",
                "samples": 3,
                "samples_recorded": 3,
                "ring_capacity": 240,
                "uncapped": false,
                "rung": 2,
                "rungs": [400, 800, 1500, 3000, 6000],
                "kbps": 800,
                "step_downs": 1,
                "step_ups": 0,
                "stable_samples": 0,
                "latest": {
                    "sequence": 3,
                    "protocol": "srt",
                    "rtt_ms": 310.0,
                    "jitter_ms": null,
                    "packet_loss_percent": 4.2,
                    "bitrate_kbps": 800.0,
                    "dropped_frames": 41,
                    "send_buffer_percent": 91.0,
                    "frames_sent": 900,
                    "bytes_sent": 90000,
                    "measurement_sources": {
                        "rtt_ms": "receiver_measured",
                        "jitter_ms": null,
                        "packet_loss_percent": "receiver_measured",
                        "bitrate_kbps": "local_estimate",
                        "dropped_frames": "local_estimate",
                        "send_buffer_percent": "local_estimate",
                        "delivery": "local_estimate"
                    },
                    "recorded_at_ms": 1200
                },
                "healthy": false,
                "advisories": ["the retransmission budget is exhausted"],
                "thresholds": crate::stream_health::AbrThresholds::default().to_json()
            }],
            "destination_count": 1,
            "ring_capacity": 240,
            "uncapped": false,
            "thresholds": crate::stream_health::AbrThresholds::default().to_json()
        }));
        let one_dest_joined = one_dest_lines.join("\n");
        assert!(
            one_dest_joined.contains("(rx)")
                && one_dest_joined.contains("(local est.)")
                && one_dest_joined.contains("jitter n/a"),
            "status formatter must distinguish receiver measurements, local estimates, and n/a: {one_dest_joined}"
        );
        assert_clean(one_dest_lines, "status with one destination");
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "watch",
                "destination": "stage",
                "protocol": "srt",
                "url": "srt://127.0.0.1:9000",
                "rungs": [400, 800, 1500, 3000, 6000],
                "ring_capacity": 240
            })),
            "watch",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "unwatch",
                "destination": "stage",
                "destination_count": 0
            })),
            "unwatch",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "sample",
                "destination": "stage",
                "protocol": "srt",
                "sample": {
                    "sequence": 3,
                    "protocol": "srt",
                    "rtt_ms": 310.0,
                    "jitter_ms": 71.0,
                    "packet_loss_percent": 4.2,
                    "bitrate_kbps": 800.0,
                    "dropped_frames": 41,
                    "send_buffer_percent": 91.0,
                    "frames_sent": 900,
                    "bytes_sent": 90000,
                    "recorded_at_ms": 1200
                },
                "decision": {
                    "sequence": 3,
                    "action": "stepped_down",
                    "rung_before": 2,
                    "rung_after": 3,
                    "kbps_before": 800,
                    "kbps_after": 400,
                    "reasons": ["round-trip time 310.0 ms is at or above 250.0 ms"]
                },
                "rung": 3,
                "kbps": 400
            })),
            "sample",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "ladder",
                "destination": "stage",
                "rungs": [400, 800, 1500, 3000, 6000],
                "rung": 1,
                "kbps": 400
            })),
            "ladder",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "thresholds",
                "destination": "stage",
                "thresholds": crate::stream_health::AbrThresholds::default().to_json(),
                "watched_metrics": ["rtt_ms", "jitter_ms"]
            })),
            "thresholds",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "evaluate",
                "destination": "stage",
                "samples_read": 2,
                "decisions": [{
                    "sequence": 2,
                    "action": "unchanged",
                    "rung_before": 1,
                    "rung_after": 1,
                    "kbps_before": 400,
                    "kbps_after": 400,
                    "reasons": []
                }],
                "rung": 1,
                "rungs": [400, 800, 1500, 3000, 6000],
                "kbps": 400,
                "step_downs": 0,
                "step_ups": 0
            })),
            "evaluate",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "window",
                "destination": "stage",
                "protocol": "srt",
                "ring_capacity": 240,
                "uncapped": false,
                "samples": [{
                    "sequence": 1,
                    "protocol": "srt",
                    "rtt_ms": 40.0,
                    "jitter_ms": 2.0,
                    "packet_loss_percent": 0.0,
                    "bitrate_kbps": 3000.0,
                    "dropped_frames": 0,
                    "send_buffer_percent": 20.0,
                    "frames_sent": 300,
                    "bytes_sent": 30000,
                    "recorded_at_ms": 100
                }]
            })),
            "window",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "window",
                "destination": "stage",
                "protocol": "srt",
                "ring_capacity": 0,
                "uncapped": true,
                "samples": []
            })),
            "empty window",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "protocol",
                "protocols": [{
                    "protocol": "srt",
                    "legs": 1,
                    "healthy": false,
                    "destinations": [{
                        "destination": "stage",
                        "verdict": {
                            "protocol": "srt",
                            "healthy": false,
                            "advisories": ["the retransmission budget is exhausted"]
                        },
                        "sample": {
                            "sequence": 3,
                            "protocol": "srt",
                            "rtt_ms": 310.0,
                            "jitter_ms": 71.0,
                            "packet_loss_percent": 4.2,
                            "bitrate_kbps": 800.0,
                            "dropped_frames": 41,
                            "send_buffer_percent": 91.0,
                            "frames_sent": 900,
                            "bytes_sent": 90000,
                            "recorded_at_ms": 1200
                        }
                    }]
                }]
            })),
            "protocol",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "clear",
                "destination": "stage",
                "samples": 0
            })),
            "clear",
        );
        assert_clean(
            format_stream_health_lines(&serde_json::json!({
                "action": "reset",
                "destination": "stage",
                "rung": 0,
                "kbps": 400
            })),
            "reset",
        );
    }

    #[test]
    fn render_delay_operations_panel_payloads_and_formatter_match_backend() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("render-delay-op-panel");
        let mut app = App::new(start(true));
        app.action("operations_page").unwrap();

        assert!(
            operation_names().contains(&"render_delay"),
            "render_delay must be listed in Operations"
        );
        app.action("op:kind:render_delay").unwrap();
        assert_eq!(app.operation.kind, "render_delay");
        assert_eq!(app.operation.action, "set");

        // Every action the .dzv3 declaration names must be reachable from the
        // panel, and the panel must not offer an action the declaration does
        // not name. The two surfaces are the same list.
        let declared: Vec<String> = operation_widget()["controls"]["render_delay"]["actions"]
            .as_array()
            .expect("render_delay actions")
            .iter()
            .filter_map(OperationValue::as_str)
            .map(str::to_owned)
            .collect();
        assert_eq!(declared, vec!["set", "clear", "status", "list"]);
        for action in &declared {
            app.action(&format!("op:action:{action}")).unwrap();
            assert_eq!(app.operation.action, action.as_str());
            let payload: OperationValue =
                serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
            assert_eq!(payload["action"], action.as_str());
        }

        // Each action reads its own fields. The panel shows and sends exactly
        // the set the engine accepts for that action, and nothing another
        // action's fields leak across the switch.
        let expect_fields = |app: &App, action: &str, expected: &[&str]| {
            let shown: Vec<&str> = app
                .operation
                .visible_fields()
                .iter()
                .filter_map(|spec| spec.split(':').next())
                .collect();
            assert_eq!(shown, expected, "render_delay/{action} shows the wrong fields");
        };
        app.action("op:action:set").unwrap();
        expect_fields(
            &app,
            "set",
            &[
                "source",
                "delay_ms",
                "delay_frames",
                "unit",
                "enabled",
                "frame_rate_num",
                "frame_rate_den",
            ],
        );
        app.action("op:action:clear").unwrap();
        expect_fields(&app, "clear", &["source"]);
        app.action("op:action:status").unwrap();
        expect_fields(&app, "status", &[]);
        app.action("op:action:list").unwrap();
        expect_fields(&app, "list", &[]);

        // A set payload carries the fields the panel filled in and nothing else.
        app.action("op:action:set").unwrap();
        app.action("op:field:source").unwrap();
        app.input("studio-1");
        app.action("op:field:delay_ms").unwrap();
        app.input("120");
        app.action("op:choice:unit:frames").unwrap();
        app.action("op:field:delay_frames").unwrap();
        app.input("3");
        let set_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            set_payload,
            serde_json::json!({
                "action": "set",
                "source": "studio-1",
                "delay_ms": 120,
                "unit": "frames",
                "delay_frames": 3
            })
        );

        // A clear payload names only the source it clears. The panel keeps the
        // value the field already carries, and the fields the clear action
        // does not read do not travel with it.
        app.action("op:action:clear").unwrap();
        let clear_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(
            clear_payload,
            serde_json::json!({"action": "clear", "source": "studio-1"})
        );

        // The formatter must read the real backend response shapes and never
        // leak raw JSON or an unwrapped line into the panel.
        let assert_clean = |lines: Vec<String>, label: &str| {
            assert!(!lines.is_empty(), "{label}: the formatter produced no lines");
            for line in &lines {
                assert!(
                    !line.trim_start().starts_with('{'),
                    "{label}: raw JSON line {line:?}"
                );
                assert!(line.chars().count() <= 108, "{label}: unwrapped line {line:?}");
            }
        };
        assert_clean(
            format_render_delay_lines(&serde_json::json!({
                "action": "status",
                "capture_running": false,
                "default": {
                    "enabled": true,
                    "delay_ms": 120,
                    "delay_frames": 3,
                    "unit": "milliseconds",
                    "frame_rate_num": 25,
                    "frame_rate_den": 1,
                    "effective_delay_ms": 120
                },
                "source": "studio-1",
                "delay": {
                    "enabled": true,
                    "delay_ms": 120,
                    "delay_frames": 3,
                    "unit": "milliseconds",
                    "frame_rate_num": 25,
                    "frame_rate_den": 1,
                    "effective_delay_ms": 120
                },
                "sources": [{
                    "enabled": true,
                    "delay_ms": 120,
                    "delay_frames": 3,
                    "unit": "milliseconds",
                    "frame_rate_num": 25,
                    "frame_rate_den": 1,
                    "effective_delay_ms": 120,
                    "source": "studio-1"
                }],
                "capture_sources": []
            })),
            "status",
        );
        assert_clean(
            format_render_delay_lines(&serde_json::json!({
                "action": "clear",
                "capture_running": true,
                "default": {
                    "enabled": false,
                    "delay_ms": 0,
                    "delay_frames": 0,
                    "unit": "milliseconds",
                    "frame_rate_num": 25,
                    "frame_rate_den": 1,
                    "effective_delay_ms": 0
                },
                "source": "studio-1",
                "removed": true,
                "sources": [],
                "capture_sources": [{
                    "enabled": true,
                    "delay_ms": 120,
                    "delay_frames": 3,
                    "unit": "milliseconds",
                    "frame_rate_num": 25,
                    "frame_rate_den": 1,
                    "effective_delay_ms": 120,
                    "source": "studio-1",
                    "queued_frames": 3,
                    "buffered_bytes": 12288,
                    "released_frames": 2,
                    "dropped_frames": 0
                }]
            })),
            "clear",
        );
    }

    #[test]
    fn format_scene_collections_lines_renders_neutral_labels_and_zero_raw_json() {
        let samples = vec![
            serde_json::json!({
                "action": "list",
                "count": 2,
                "profile_count": 1,
                "collections": [
                    {"name": "Studio Main", "scenes": 3, "sources": 5, "profiles": 1, "active_scene": "Live", "active_profile": "Stream 1440p"},
                    {"name": "Podcast", "scenes": 1, "sources": 2, "profiles": 0}
                ],
                "profiles": [
                    {"name": "Stream 1440p", "video": {"width": 2560, "height": 1440}, "encoder": {"codec": "h264"}}
                ]
            }),
            serde_json::json!({"action": "create", "name": "Blank Show", "scenes": 1, "active_scene": "Scene", "path": "/tmp/Blank Show.json"}),
            serde_json::json!({
                "action": "show",
                "name": "Studio Main",
                "scenes": 1,
                "sources": 2,
                "profiles": 1,
                "path": "/tmp/Studio Main.json",
                "collection": {"scenes": [{"name": "Live", "items": [{"name": "Cam"}, {"name": "Mic"}]}]}
            }),
            serde_json::json!({
                "action": "export",
                "name": "Studio Main",
                "format": crate::scene_collections::INTERCHANGE_FORMAT,
                "scenes": 2,
                "sources": 3,
                "bytes": 1024,
                "path": "/tmp/out.json",
                "sha256": "abc123"
            }),
            serde_json::json!({
                "action": "import",
                "name": "Imported Show",
                "format": crate::scene_collections::INTERCHANGE_FORMAT,
                "scenes": 2,
                "sources": 4,
                "saved": "/tmp/Imported Show.json",
                "unmapped_sources": [],
                "unassigned_sources": []
            }),
            serde_json::json!({"action": "duplicate", "source": "Studio Main", "name": "Studio Copy", "scenes": 3, "path": "/tmp/Studio Copy.json"}),
            serde_json::json!({"action": "rename", "from": "Studio Copy", "name": "Studio Renamed", "path": "/tmp/Studio Renamed.json"}),
            serde_json::json!({"action": "delete", "name": "Studio Renamed", "archived": "/tmp/archive/Disc-Library__Scene-Collection-Studio-Renamed__2026-12-21__12-00-00Z.json"}),
            serde_json::json!({"action": "switch", "name": "Studio Main", "scenes": 3, "sources": 5, "active_scene": "Live", "active_profile": "Stream 1440p"}),
            serde_json::json!({
                "action": "detect_missing",
                "collection": "Studio Main",
                "missing": [
                    {"scene": "Live", "source": "Clip", "field": "settings.local_file", "path": "/missing/clip.mp4", "candidate": "/found/clip.mp4"}
                ]
            }),
            serde_json::json!({
                "action": "relink",
                "dry_run": false,
                "relinked": [{"source": "Clip", "from": "/missing/clip.mp4", "to": "/found/clip.mp4"}],
                "still_missing": []
            }),
            serde_json::json!({
                "action": "profiles_list",
                "profiles": [
                    {"name": "Stream 1440p", "video": {"width": 2560, "height": 1440}, "encoder": {"codec": "h264"}}
                ]
            }),
            serde_json::json!({"action": "profiles_create", "name": "Podcast Audio", "path": "/tmp/profiles/Podcast Audio.json"}),
            serde_json::json!({"action": "profiles_duplicate", "source": "Podcast Audio", "name": "Podcast Copy", "path": "/tmp/profiles/Podcast Copy.json"}),
            serde_json::json!({"action": "profiles_rename", "from": "Podcast Copy", "name": "Podcast Final", "path": "/tmp/profiles/Podcast Final.json"}),
            serde_json::json!({"action": "profiles_delete", "name": "Podcast Final", "archived": "/tmp/profiles/archive/Disc-Library__Profile-Podcast-Final__2026-12-21__12-00-00Z.json"}),
            serde_json::json!({
                "action": "profiles_export",
                "name": "Stream 1440p",
                "format": crate::scene_collections::INTERCHANGE_PROFILE_FORMAT,
                "bytes": 512,
                "path": "/tmp/prof.json"
            }),
            serde_json::json!({"action": "profiles_import", "name": "Stream 1440p", "saved": "/tmp/profiles/Stream 1440p.json"}),
            serde_json::json!({
                "action": "profiles_apply",
                "collection": "Studio Main",
                "profile": "Stream 1440p",
                "active_profile": "Stream 1440p",
                "video": {"width": 2560, "height": 1440, "frame_rate_numerator": 60, "frame_rate_denominator": 1},
                "audio": {"sample_rate_hz": 48000, "channels": 2},
                "applied_settings": {"video.canvas_width": 2560, "video.fps_num": 60},
                "path": "/tmp/Studio Main.json"
            }),
        ];

        for sample in &samples {
            let lines = format_scene_collections_lines(sample);
            assert!(!lines.is_empty(), "empty lines for {sample}");
            for line in &lines {
                assert!(
                    !line.contains('{'),
                    "raw JSON brace leaked into formatted line {line:?} for {sample}"
                );
                assert!(
                    !line.contains(crate::scene_collections::INTERCHANGE_FORMAT)
                        && !line.contains(crate::scene_collections::INTERCHANGE_PROFILE_FORMAT)
                        && !line.to_ascii_lowercase().contains("obs"),
                    "format identifier leaked into GUI line {line:?}"
                );
            }
        }
        let export_lines = format_scene_collections_lines(&samples[3]);
        assert!(
            export_lines[0].contains("interchange scene collection"),
            "{export_lines:?}"
        );
        let prof_export_lines = format_scene_collections_lines(&samples[16]);
        assert!(
            prof_export_lines[0].contains("interchange profile"),
            "{prof_export_lines:?}"
        );
        let list_lines = format_scene_collections_lines(&samples[0]);
        assert!(list_lines.iter().any(|l| l.contains("Studio Main")), "{list_lines:?}");
        assert!(list_lines.iter().any(|l| l.contains("Stream 1440p")), "{list_lines:?}");
    }

    #[test]
    fn scene_collections_operations_gui_renders_multiline_results_and_pro_dock_uses_configured_dir() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("scene-collections-gui-layout");
        let custom_dir = data.path.join("custom-scene-collections");
        fs::create_dir_all(&custom_dir).unwrap();

        // Configure scene_collections.directory to the custom folder.
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            format!("scene_collections.directory={}", custom_dir.display()),
        ])
        .unwrap();

        // Seed two collections (one with a missing LUT/media path) and one profile in custom_dir.
        crate::scene_collections::create(&custom_dir, "Alpha Show").unwrap();
        let mut beta = crate::scene_collections::Collection::new("Beta Show");
        beta.active_scene = Some("Stage".to_owned());
        beta.scenes.push(crate::scene_collections::Scene {
            name: "Stage".to_owned(),
            items: vec![crate::scene_collections::Item {
                name: "Missing Clip".to_owned(),
                kind: "media".to_owned(),
                source_id: Some("ffmpeg_source".to_owned()),
                visible: true,
                position: [0.0, 0.0],
                size: [1920.0, 1080.0],
                scale: [1.0, 1.0],
                rotation: 0.0,
                opacity: 1.0,
                crop: crate::scene_collections::Crop::default(),
                filters: Vec::new(),
                hotkeys: Vec::new(),
                settings: serde_json::json!({"local_file": "/missing/beta-clip.mp4"})
                    .as_object()
                    .unwrap()
                    .clone(),
                preserved: serde_json::Map::new(),
                item_preserved: serde_json::Map::new(),
            }],
            preserved: serde_json::Map::new(),
            preserved_settings: serde_json::Map::new(),
        });
        crate::scene_collections::write_collection(&custom_dir, &beta).unwrap();
        crate::scene_collections::create_profile(&custom_dir, "Studio 1080p").unwrap();

        let mut app = App::new(start(true));
        let mut canvas_750 = Canvas::new(1200, 750);
        let mut canvas_1080 = Canvas::new(1920, 1080);
        app.action("operations_page").unwrap();
        app.action("op:kind:scene_collections").unwrap();

        // Check list, profiles_list, and detect_missing at both 1200x750 and 1920x1080.
        for (action_key, extra_col, expected_line) in [
            ("list", None, "Alpha Show"),
            ("profiles_list", None, "Studio 1080p"),
            ("detect_missing", Some("Beta Show"), "beta-clip.mp4"),
        ] {
            app.action(&format!("op:action:{action_key}")).unwrap();
            if let Some(col) = extra_col {
                app.action("op:field:collection").unwrap();
                app.input(col);
            }
            execute(&mut app, &mut canvas_750);
            let resp = app
                .operation
                .last_response
                .as_ref()
                .expect("scene_collections response populated");
            let lines = format_scene_collections_lines(resp);
            assert!(
                lines.len() >= 2,
                "{action_key} must format multi-line results: {lines:?}"
            );
            assert!(
                lines.iter().any(|l| l.contains(expected_line)),
                "{action_key} missing expected detail {expected_line:?}: {lines:?}"
            );
            // Verify submit button leaves plenty of vertical room for multi-line results (>= 8 lines) at 1200x750 and 1920x1080.
            for (canvas, min_lines) in [(&mut canvas_750, 8i32), (&mut canvas_1080, 20i32)] {
                app.draw(canvas);
                let submit = app
                    .hits
                    .iter()
                    .find(|h| h.action == "op:execute")
                    .expect("Run operation button");
                let start_y = submit.y + 48 + 24;
                let available_lines = (canvas.h as i32 - 44 - start_y) / 20;
                assert!(
                    available_lines >= min_lines,
                    "{action_key} at {}x{} clipped to {available_lines} lines (submit_y={})",
                    canvas.w,
                    canvas.h,
                    submit.y
                );
            }
        }

        // GUI export and profiles_export expose `op:toggle:overwrite` (default false),
        // refuse silent overwrite until toggled on, and relative exports never pollute `list`.
        let rel_gui_dir = format!(
            "bloat/tmp/sc-gui-rel-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let rel_col_export = format!("{rel_gui_dir}/alpha_gui_export.json");
        let abs_prof_export = data.path.join("studio_1080p_gui_export.json");

        app.operation.fields.remove("collection");
        app.operation.fields.remove("path");
        app.operation.fields.remove("overwrite");
        app.action("op:action:export").unwrap();
        app.draw(&mut canvas_750);
        assert!(
            app.hits.iter().any(|h| h.action == "op:toggle:overwrite"),
            "export action must expose op:toggle:overwrite in GUI"
        );
        app.action("op:field:collection").unwrap();
        app.input("Alpha Show");
        app.action("op:field:path").unwrap();
        app.input(&rel_col_export);
        execute(&mut app, &mut canvas_750);
        assert!(
            app.operation.last_response.is_some(),
            "first GUI export failed: {}",
            app.operation.result
        );
        assert!(
            !custom_dir.join("alpha_gui_export.json").exists(),
            "relative GUI export must not write into scene-collections"
        );
        // Second export to the same path without overwrite is refused.
        execute(&mut app, &mut canvas_750);
        assert!(
            app.operation.last_response.is_none()
                && app.operation.result.contains("already exists"),
            "expected GUI export overwrite refusal, got: {:?}",
            app.operation.result
        );
        // Toggling overwrite on allows replacing the export file.
        app.action("op:toggle:overwrite").unwrap();
        execute(&mut app, &mut canvas_750);
        assert!(
            app.operation.last_response.is_some(),
            "GUI export with overwrite=true failed: {}",
            app.operation.result
        );

        // GUI `profiles_export` also exposes `op:toggle:overwrite` and enforces overwrite protection.
        app.operation.fields.remove("overwrite");
        app.operation.fields.remove("path");
        app.action("op:action:profiles_export").unwrap();
        app.draw(&mut canvas_750);
        assert!(
            app.hits.iter().any(|h| h.action == "op:toggle:overwrite"),
            "profiles_export action must expose op:toggle:overwrite in GUI"
        );
        app.action("op:field:profile").unwrap();
        app.input("Studio 1080p");
        app.action("op:field:path").unwrap();
        app.input(&abs_prof_export.display().to_string());
        execute(&mut app, &mut canvas_750);
        assert!(
            app.operation.last_response.is_some(),
            "first GUI profiles_export failed: {}",
            app.operation.result
        );
        execute(&mut app, &mut canvas_750);
        assert!(
            app.operation.last_response.is_none()
                && app.operation.result.contains("already exists"),
            "expected GUI profiles_export overwrite refusal, got: {:?}",
            app.operation.result
        );
        app.action("op:toggle:overwrite").unwrap();
        execute(&mut app, &mut canvas_750);
        assert!(
            app.operation.last_response.is_some(),
            "GUI profiles_export with overwrite=true failed: {}",
            app.operation.result
        );

        // Confirm GUI `list` still has exact count 2 (no duplicate from relative export).
        app.action("op:action:list").unwrap();
        execute(&mut app, &mut canvas_750);
        assert_eq!(
            app.operation.last_response.as_ref().unwrap()["count"],
            2,
            "GUI list polluted after relative export: {:?}",
            app.operation.last_response
        );
        let _ = fs::remove_dir_all(std::env::current_dir().unwrap().join(&rel_gui_dir));

        // Pro workspace scenes dock must read collections from configured `scene_collections.directory`.
        crate::engine_cli::settings_command(&[
            "--settings-set".to_owned(),
            "capture.mode=professional".to_owned(),
        ])
        .unwrap();
        app.studio_settings = crate::engine_cli::runtime_settings().unwrap();
        app.action("capture_page").unwrap();
        app.draw(&mut canvas_750);
        assert!(
            app.hits.iter().any(|h| h.action == "pro:collection_next"),
            "Pro workspace collection switcher must be enabled when configured directory holds collections"
        );
        app.action("pro:collection_next").unwrap();
        let active_after = crate::engine_cli::runtime_settings()
            .unwrap()
            .get_text("scene_collections.active_collection")
            .unwrap();
        assert!(
            active_after == "Alpha Show" || active_after == "Beta Show",
            "Pro workspace switched to unexpected collection: {active_after:?}"
        );
    }

    #[test]
    fn disc_mastering_gui_formats_labeled_result_lines_without_raw_json() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("disc-mastering-gui-lines");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        let disc_idx = operation_names()
            .iter()
            .position(|&name| name == "disc_mastering")
            .expect("disc_mastering in operations");
        app.action(&format!("op:page:{}", disc_idx / 4)).unwrap();
        app.action("op:kind:disc_mastering").unwrap();

        let assert_labeled_no_braces = |lines: &[String], expected_prefix: &str| {
            assert!(!lines.is_empty(), "expected non-empty labeled lines for {expected_prefix}");
            assert!(
                lines[0].starts_with(expected_prefix),
                "expected first line to start with {expected_prefix:?}, got {:?}",
                lines[0]
            );
            for line in lines {
                let trimmed = line.trim();
                assert!(
                    !trimmed.starts_with('{')
                        && !trimmed.starts_with('}')
                        && !trimmed.contains('{')
                        && !trimmed.contains('}'),
                    "disc_mastering GUI formatted line must not contain raw JSON braces: {line:?}"
                );
            }
        };

        // 1. Real GUI `master_iso` execution renders labeled lines (no raw `{`).
        let sample = data.path.join("notes.txt");
        let iso_out = data.path.join("labeled_master.iso");
        fs::write(&sample, b"Labeled GUI output verification payload\n").unwrap();
        for (key, val) in [
            ("source", sample.to_str().unwrap()),
            ("output", iso_out.to_str().unwrap()),
            ("volume_label", "LABELED_ISO"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(val);
        }
        execute(&mut app, &mut canvas);
        let (iso_lines, iso_tab) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("disc_mastering master_iso must return formatted lines");
        assert_eq!(iso_tab, "Details");
        assert_labeled_no_braces(&iso_lines, "Disc mastering (ISO/UDF image): verified");
        assert!(iso_lines.iter().any(|l| l.contains("LABELED_ISO")));
        assert!(iso_lines.iter().any(|l| l.starts_with("Output: ")));
        assert!(iso_lines.iter().any(|l| l.starts_with("SHA-256: ")));

        // 2. Real GUI `verify` execution renders labeled lines.
        app.action("op:action:verify").unwrap();
        app.operation.fields.insert("path".into(), iso_out.display().to_string());
        execute(&mut app, &mut canvas);
        let (ver_lines, _) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("disc_mastering verify must return formatted lines");
        assert_labeled_no_braces(&ver_lines, "Disc verification (ISO/UDF): verified");

        // 3. Real GUI `list_burners` execution renders labeled lines.
        app.action("op:action:list_burners").unwrap();
        execute(&mut app, &mut canvas);
        let (burner_lines, _) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("disc_mastering list_burners must return formatted lines");
        assert_labeled_no_braces(&burner_lines, "Optical burners:");

        // 4. Real GUI error (re-running `master_iso` onto existing `iso_out`) renders labeled `Error:` line.
        app.action("op:action:master_iso").unwrap();
        app.operation.source = sample.display().to_string();
        app.operation.output = iso_out.display().to_string();
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_none());
        let (err_lines, _) = operation_result_lines(
            app.operation.kind,
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("disc_mastering error must return formatted lines");
        assert_labeled_no_braces(&err_lines, "Error:");
        assert!(
            err_lines.join(" ").contains("already exists"),
            "expected wrapped error lines to mention 'already exists', got: {err_lines:?}"
        );

        // 5. Verify all remaining disc_mastering action response shapes format to labeled lines with zero `{`.
        for (sample_resp, prefix) in [
            (
                serde_json::json!({
                    "action": "author_cdda",
                    "verified": true,
                    "album_title": "Acoustic Session",
                    "album_performer": "Studio Quartet",
                    "total_frames": 300,
                    "total_bytes": 705_600,
                    "duration_ms": 4000,
                    "cue_path": "/tmp/session.cue",
                    "bin_path": "/tmp/session.bin",
                    "cdt_path": "/tmp/session.cdt",
                    "bin_sha256": "0123456789abcdef",
                    "tracks": [{"track": 1, "title": "Opening", "index01": "00:02:00", "frame_count": 150, "byte_len": 352_800}]
                }),
                "Audio CD-DA mastering: verified",
            ),
            (
                serde_json::json!({
                    "action": "author_mp3_cd",
                    "verified": true,
                    "album_title": "Road Mix",
                    "album_performer": "Ensemble",
                    "bitrate_kbps": 192,
                    "track_count": 1,
                    "total_bytes": 48_000,
                    "duration_ms": 2000,
                    "playlist_written": true,
                    "output": "/tmp/road_mix.iso",
                    "tracks": [{"track": 1, "disc_path": "01_Opening.mp3", "bitrate_kbps": 192, "sample_rate": 44100, "frame_count": 76}]
                }),
                "MP3 CD authoring: verified",
            ),
            (
                serde_json::json!({
                    "action": "author_dvd",
                    "verified": true,
                    "volume_label": "FEATURE_DVD",
                    "menu_title": "Feature Presentation",
                    "width": 720,
                    "height": 480,
                    "aspect": "16:9",
                    "audio_coding": "LPCM",
                    "duration_ms": 5000,
                    "total_vob_sectors": 64,
                    "output": "/tmp/feature_dvd",
                    "chapters": [{"chapter": 1, "title": "Intro", "start_ms": 0, "first_sector": 0, "last_sector": 63}]
                }),
                "DVD-Video authoring: verified",
            ),
            (
                serde_json::json!({
                    "action": "author_bdmv",
                    "verified": true,
                    "volume_label": "FEATURE_BD",
                    "disc_title": "High Definition Disc",
                    "video_coding": "H.264",
                    "audio_coding": "LPCM",
                    "duration_ms": 5000,
                    "m2ts_packet_count": 128,
                    "m2ts_bytes": 24_576,
                    "output": "/tmp/feature_bd",
                    "chapters": [{"chapter": 1, "title": "Scene 1", "start_ms": 0, "source_packet": 0}]
                }),
                "Blu-ray BDMV authoring: verified",
            ),
            (
                serde_json::json!({
                    "action": "burn_disc",
                    "verified": true,
                    "device": "/dev/sr0",
                    "profile": "DVD-R",
                    "start_lba": 0,
                    "sectors_written": 512,
                    "bytes_written": 1_048_576,
                    "finalized": true,
                    "image_sha256": "abcdef0123456789"
                }),
                "Optical burn (data/video disc): verified",
            ),
        ] {
            let (lines, tab) =
                operation_result_lines("disc_mastering", Some(&sample_resp), "").unwrap();
            assert_eq!(tab, "Details");
            assert_labeled_no_braces(&lines, prefix);
        }
    }

    #[test]
    fn whep_studio_viewer_control_starts_the_endpoint_and_reads_back_its_state() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("whep-studio-viewer");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);

        // 1. The operations page offers the WHEP studio viewer control.
        app.action("operations_page").unwrap();
        app.action("op:kind:whep_studio").unwrap();
        app.draw(&mut canvas);
        for action in [
            "op:action:start",
            "op:action:stop",
            "op:action:status",
            "op:action:sessions",
            "op:action:connect",
            "op:action:disconnect",
        ] {
            assert!(
                app.hits.iter().any(|hit| hit.action == action),
                "the WHEP control offers {action}"
            );
        }
        for field in [
            "op:field:name",
            "op:field:url",
            "op:field:http_port",
            "op:field:bind",
            "op:field:token",
        ] {
            assert!(
                app.hits.iter().any(|hit| hit.action == field),
                "the WHEP control offers {field}"
            );
        }
        assert!(
            app.hits.iter().any(|hit| hit.action == "op:toggle:yolo"),
            "the WHEP control offers the yolo toggle"
        );

        // 2. Populate ALL start fields (including bind, http_port, token, yolo)
        //    and start the endpoint; later status/sessions/stop actions must
        //    filter out start-only fields automatically (P2-3).
        app.action("op:field:name").unwrap();
        app.operation.input("ui-ep");
        app.action("op:field:http_port").unwrap();
        app.operation.input("0");
        app.action("op:field:bind").unwrap();
        app.operation.input("127.0.0.1");
        app.action("op:field:token").unwrap();
        app.operation.input("ui-secret");
        app.action("op:toggle:yolo").unwrap();

        app.action("op:action:start").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "start failed: {}",
            app.operation.result
        );
        let (lines, _) = operation_result_lines(
            "whep_studio",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("the WHEP result formats human-readable lines");
        assert!(lines[0].starts_with("WHEP studio viewer:"), "{lines:?}");
        assert!(
            lines.iter().any(|line| line.contains("Signaling port:")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|line| line.contains("Resource mode: YOLO")),
            "{lines:?}"
        );
        assert!(
            lines.iter().all(|line| !line.trim_start().starts_with('{')),
            "{lines:?}"
        );

        // 3. Status works with start fields still populated and reports YOLO mode.
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "status failed with start fields filled (P2-3): {}",
            app.operation.result
        );
        let (lines, _) = operation_result_lines(
            "whep_studio",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("the WHEP status formats human-readable lines");
        assert!(lines[0].contains("listening"), "{lines:?}");
        assert!(
            lines.iter().any(|line| line.contains("Resource mode: YOLO")),
            "{lines:?}"
        );

        // 4. Sessions works with start fields still populated.
        app.action("op:action:sessions").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "sessions failed with start fields filled (P2-3): {}",
            app.operation.result
        );

        // 5. Stop works with start fields still populated and restores standard mode.
        app.action("op:action:stop").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            app.operation.last_response.is_some(),
            "stop failed with start fields filled (P2-3): {}",
            app.operation.result
        );
        let (lines, _) = operation_result_lines(
            "whep_studio",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("the WHEP stop formats human-readable lines");
        assert!(lines[0].contains("stopped"), "{lines:?}");
        assert!(
            lines.iter().any(|line| line.contains("Resource mode: STANDARD")),
            "{lines:?}"
        );
    }

    #[test]
    fn audio_loudness_mastering_and_route_run_through_operations_panel_with_formatted_lines() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("ops-audio-loudness-mastering-route");
        let src_flac = data.path.join("src.flac");
        let track = disc_library::audio_codecs::PcmTrack {
            sample_rate: 48_000,
            channels: 2,
            samples: (0..48_000usize)
                .flat_map(|i| {
                    let v = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin() as f32
                        * 0.08;
                    [v, v]
                })
                .collect(),
            language: *b"eng",
            name: "Main".to_owned(),
        };
        fs::write(
            &src_flac,
            disc_library::audio_codecs::flac::encode_flac(&track).unwrap(),
        )
        .unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();

        // 1. audio_loudness -> .flac
        let out_loud = data.path.join("out_loud.flac");
        app.action("op:kind:audio_loudness").unwrap();
        assert!(app.operation.effective_bool("dialogue"));
        assert!(app.operation.effective_bool("limit"));
        app.action("op:field:source").unwrap();
        app.input(src_flac.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(out_loud.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let loud_json: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(loud_json["format"], "flac");
        assert!(out_loud.is_file());
        let (loud_lines, _) = operation_result_lines(
            "audio_loudness",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("audio_loudness formats human-readable lines");
        assert!(loud_lines[0].starts_with("Audio loudness:"), "{loud_lines:?}");
        assert!(loud_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{loud_lines:?}");

        // 2. audio_mastering -> .m4a (reuses persisted `source` path box across operation switch)
        let out_master = data.path.join("out_master.m4a");
        app.action("op:kind:audio_mastering").unwrap();
        assert!(app.operation.effective_bool("limit"));
        assert!(app.operation.effective_bool("cleanup"));
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(out_master.to_str().unwrap());
        app.action("op:choice:arrangement:mono").unwrap();
        execute(&mut app, &mut canvas);
        let master_json: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(master_json["format"], "m4a");
        assert_eq!(master_json["channels"], 1);
        assert!(out_master.is_file());
        let (master_lines, _) = operation_result_lines(
            "audio_mastering",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("audio_mastering formats human-readable lines");
        assert!(master_lines[0].starts_with("Audio mastering:"), "{master_lines:?}");
        assert!(master_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{master_lines:?}");

        // 3. audio_route -> .mkv with .ogg stem
        let out_route = data.path.join("out_route.mkv");
        let stems_dir = data.path.join("stems");
        app.action("op:kind:audio_route").unwrap();
        app.action("op:list:sources").unwrap();
        app.action("op:cell:source").unwrap();
        app.input(src_flac.to_str().unwrap());
        app.action("op:cell:bus").unwrap();
        app.input("0");
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        app.action("op:list:buses").unwrap();
        app.action("op:cell:name").unwrap();
        app.input("main");
        app.action("op:cell:channels").unwrap();
        app.input("2");
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(out_route.to_str().unwrap());
        app.action("op:field:stems_dir").unwrap();
        app.input(stems_dir.to_str().unwrap());
        app.action("op:choice:stem_format:ogg").unwrap();
        execute(&mut app, &mut canvas);
        let route_json: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(route_json["format"], "mkv");
        assert!(out_route.is_file());
        assert!(stems_dir.join("main.ogg").is_file());
        let (route_lines, _) = operation_result_lines(
            "audio_route",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("audio_route formats human-readable lines");
        assert!(route_lines[0].starts_with("Audio routing:"), "{route_lines:?}");
        assert!(route_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{route_lines:?}");

        // 4. Scoped validation errors (SoundLevel > 0) also render human-readable
        //    Error lines (no raw `{` JSON) and leave no output file behind.
        let bad_loud = data.path.join("bad_loud.flac");
        app.action("op:kind:audio_loudness").unwrap();
        app.operation.source = src_flac.to_str().unwrap().to_owned();
        app.operation.output = bad_loud.to_str().unwrap().to_owned();
        app.operation
            .fields
            .insert("target_lufs".into(), "5".into());
        execute(&mut app, &mut canvas);
        assert!(!bad_loud.exists(), "invalid target_lufs must not write output");
        assert!(app.operation.result.starts_with("Error:"), "{}", app.operation.result);
        let (err_lines, _) = operation_result_lines(
            "audio_loudness",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("audio_loudness error formats human-readable lines");
        assert!(err_lines[0].starts_with("Error:"), "{err_lines:?}");
        assert!(err_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{err_lines:?}");

        let bad_master = data.path.join("bad_master.flac");
        app.action("op:kind:audio_mastering").unwrap();
        app.operation.source = src_flac.to_str().unwrap().to_owned();
        app.operation.output = bad_master.to_str().unwrap().to_owned();
        app.operation
            .fields
            .insert("ceiling_db".into(), "3".into());
        execute(&mut app, &mut canvas);
        assert!(!bad_master.exists(), "invalid ceiling_db must not write output");
        let (merr_lines, _) = operation_result_lines(
            "audio_mastering",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("audio_mastering error formats human-readable lines");
        assert!(merr_lines[0].starts_with("Error:"), "{merr_lines:?}");
        assert!(merr_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{merr_lines:?}");

        let (rerr_lines, _) = operation_result_lines(
            "audio_route",
            None,
            "Error: sources is required and must hold at least one source",
        )
        .expect("audio_route error formats human-readable lines");
        assert!(rerr_lines[0].starts_with("Error:"), "{rerr_lines:?}");
        assert!(rerr_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{rerr_lines:?}");

        // 5. Operations UI rejects 3-track input on single-stream output (.wav/.mp3)
        //    unless `track` or `downmix` is selected, and rejects out-of-range bitrate_kbps.
        let spa = disc_library::audio_codecs::PcmTrack {
            language: *b"spa",
            name: "Spanish".to_owned(),
            ..track.clone()
        };
        let fra = disc_library::audio_codecs::PcmTrack {
            language: *b"fra",
            name: "French".to_owned(),
            ..track.clone()
        };
        let multi_ogg = data.path.join("multi3.ogg");
        fs::write(
            &multi_ogg,
            disc_library::audio_codecs::ogg::encode_ogg_vorbis(
                &[track.clone(), spa, fra],
                192,
            )
            .unwrap(),
        )
        .unwrap();

        let rej_multi_wav = data.path.join("rej_multi.wav");
        app.action("op:kind:audio_loudness").unwrap();
        app.operation.source = multi_ogg.to_str().unwrap().to_owned();
        app.operation.output = rej_multi_wav.to_str().unwrap().to_owned();
        execute(&mut app, &mut canvas);
        assert!(
            !rej_multi_wav.exists(),
            "3-track source -> .wav must not write output without track/downmix"
        );
        assert!(
            app.operation.result.starts_with("Error:")
                && app.operation.result.contains("supports only 1 audio stream"),
            "{}",
            app.operation.result
        );

        // Explicit `track` = 1 in Operations UI writes 1 stream and reports "1 track(s)".
        let picked_wav = data.path.join("picked_track1.wav");
        app.action("op:kind:audio_loudness").unwrap();
        app.operation.source = multi_ogg.to_str().unwrap().to_owned();
        app.operation.output = picked_wav.to_str().unwrap().to_owned();
        app.action("op:field:track").unwrap();
        app.input("1");
        execute(&mut app, &mut canvas);
        let picked_json: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(picked_json["audio_tracks"], 1);
        assert!(picked_wav.is_file());
        let (picked_lines, _) = operation_result_lines(
            "audio_loudness",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .unwrap();
        assert!(picked_lines[0].contains("1 track(s)"), "{picked_lines:?}");

        // Explicit `downmix` toggle in Operations UI mixes 3 tracks -> 1 stream.
        let downmixed_flac = data.path.join("downmixed.flac");
        app.action("op:kind:audio_mastering").unwrap();
        app.operation.source = multi_ogg.to_str().unwrap().to_owned();
        app.operation.output = downmixed_flac.to_str().unwrap().to_owned();
        app.action("op:toggle:downmix").unwrap();
        execute(&mut app, &mut canvas);
        let dm_json: OperationValue =
            serde_json::from_str(&app.operation.result).expect(&app.operation.result);
        assert_eq!(dm_json["audio_tracks"], 1);
        assert!(downmixed_flac.is_file());

        // Out-of-range bitrate_kbps (5 and 99999) in Operations UI fails cleanly with no output.
        for bad_br in ["5", "99999"] {
            let bad_mp3 = data.path.join(format!("bad_br_{bad_br}.mp3"));
            app.action("op:kind:audio_loudness").unwrap();
            app.operation.source = src_flac.to_str().unwrap().to_owned();
            app.operation.output = bad_mp3.to_str().unwrap().to_owned();
            app.action("op:field:bitrate_kbps").unwrap();
            app.input(bad_br);
            execute(&mut app, &mut canvas);
            assert!(
                !bad_mp3.exists(),
                "out-of-range bitrate_kbps={bad_br} must not write output"
            );
            assert!(
                app.operation.result.starts_with("Error:")
                    && app.operation.result.contains("bitrate_kbps"),
                "{}",
                app.operation.result
            );
        }
    }

    #[test]
    fn payload_validation_error_after_success_clears_stale_response_and_shows_error() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("ops-payload-error-after-success");
        let src_wav = data.path.join("tone.wav");
        let track = disc_library::audio_codecs::PcmTrack {
            sample_rate: 48_000,
            channels: 2,
            samples: (0..48_000usize)
                .flat_map(|i| {
                    let v = (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 48_000.0).sin() as f32
                        * 0.1;
                    [v, v]
                })
                .collect(),
            language: *b"eng",
            name: "Main".to_owned(),
        };
        fs::write(
            &src_wav,
            disc_library::audio_codecs::flac::encode_flac(&track).unwrap(),
        )
        .unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();

        // 1. Run a valid audio_loudness operation to populate `last_response` and `preview`.
        let out_ok = data.path.join("gui_ok.flac");
        app.action("op:kind:audio_loudness").unwrap();
        app.action("op:field:source").unwrap();
        app.input(src_wav.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(out_ok.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(out_ok.is_file());
        assert!(
            app.operation.last_response.is_some(),
            "successful run must populate last_response"
        );
        let (ok_lines, _) = operation_result_lines(
            "audio_loudness",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("formatted success lines");
        assert!(ok_lines[0].starts_with("Audio loudness:"), "{ok_lines:?}");

        // 2. Enter non-numeric `abc` into `target_lufs` so `payload()` fails before spawning
        //    the worker thread, then click Run (`op:execute`). Stale success lines MUST be
        //    cleared and `Error: target_lufs must be a number` MUST be displayed.
        let out_bad = data.path.join("gui_bad.flac");
        app.operation.output = out_bad.to_str().unwrap().to_owned();
        app.action("op:field:target_lufs").unwrap();
        app.input("abc");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);

        assert!(
            app.operation.last_response.is_none(),
            "payload() validation failure must clear stale last_response"
        );
        assert!(
            app.operation.preview.is_none(),
            "payload() validation failure must clear stale preview"
        );
        assert!(!out_bad.exists(), "invalid payload must not write output");
        assert_eq!(app.operation.result, "Error: target_lufs must be a number");
        let (err_lines, _) = operation_result_lines(
            "audio_loudness",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("formatted error lines");
        assert_eq!(err_lines, vec!["Error: target_lufs must be a number".to_owned()]);
    }

    #[test]
    fn color_scopes_preview_displays_transparency_over_the_grid() {
        let _lock = crate::overrides::test_env_lock();
        let mut picture = crate::color_scopes::Frame::solid(3, 1, 65535).unwrap();
        picture.alpha = Some(vec![0, 32768, 65535]);
        let image = color_frame_for_canvas(picture).unwrap();
        assert_eq!([image.rgba[3], image.rgba[7], image.rgba[11]], [0, 128, 255]);
        let mut canvas = Canvas::new(1200, 750);
        draw_color_frame(&mut canvas, &image, 0, 0, 3, 1);
        let pixels = canvas.data();
        assert_eq!(&pixels[..3], &[0x545454, 0xaaaaaa, 0xffffff]);
    }

    #[test]
    fn color_scopes_ui_controls_and_readable_results() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("color-scopes-ui");
        let src = data.path.join("bars.ppm");
        let graded_out = data.path.join("graded.ppm");
        let lut_out = data.path.join("baked.cube");
        let mut ppm = b"P6\n4 2\n255\n".to_vec();
        for (r, g, b) in [
            (255u8, 0u8, 0u8),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 255),
            (0, 0, 0),
            (10, 20, 30),
            (200, 100, 50),
            (250, 250, 250),
        ] {
            ppm.extend_from_slice(&[r, g, b]);
        }
        fs::write(&src, ppm).unwrap();

        // Persist saved defaults in studio.json to verify live GUI selections override them.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"color_scopes":"{\"vectorscope_cells\":4,\"histogram_bins\":8}"}}"#,
        )
        .unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:color_scopes").unwrap();
        app.draw(&mut canvas);

        assert_eq!(app.operation.action, "measure");
        for action in ["op:action:measure", "op:action:grade", "op:action:export_lut"] {
            assert!(
                app.hits.iter().any(|h| h.action == action),
                "missing action button {action}"
            );
        }

        // Measure honors live GUI selections (scopes=vectorscope, vectorscope_cells=16)
        // overriding saved vectorscope_cells=4 from studio.json, and renders a genuine scope PNG when output is set.
        let scope_png = data.path.join("gui-vectorscope.png");
        app.action("op:field:source").unwrap();
        app.input(src.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(scope_png.to_str().unwrap());
        app.action("op:choice:scopes:vectorscope").unwrap();
        app.action("op:field:vectorscope_cells").unwrap();
        app.input("16");
        let measure_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(measure_payload["action"], "measure");
        assert_eq!(measure_payload["scopes"], "vectorscope");
        assert_eq!(measure_payload["vectorscope_cells"], 16);
        assert_eq!(measure_payload["output"], scope_png.to_str().unwrap());
        execute(&mut app, &mut canvas);
        let scope_bytes = fs::read(&scope_png).expect("GUI measure writes scope PNG");
        assert!(scope_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        let (measure_lines, label) = operation_result_lines(
            "color_scopes",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("measure formats readable lines");
        assert_eq!(label, "Scopes");
        assert!(measure_lines[0].starts_with("Colour scopes"), "{measure_lines:?}");
        assert!(
            measure_lines
                .iter()
                .any(|l| l.starts_with("Scope image (512x512 PNG):")),
            "GUI measure must report rendered scope image: {measure_lines:?}"
        );
        assert!(
            measure_lines.iter().any(|l| l.contains("Vectorscope (16x16)")),
            "live GUI vectorscope_cells=16 must override saved 4: {measure_lines:?}"
        );
        assert!(
            measure_lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "must never render raw JSON: {measure_lines:?}"
        );

        // Switching to grade strips measure-only fields (scopes, vectorscope_cells)
        // from the payload and writes the real graded picture.
        app.action("op:action:grade").unwrap();
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(graded_out.to_str().unwrap());
        app.action("op:field:shadow_red").unwrap();
        app.input("0.25");
        let grade_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(grade_payload["action"], "grade");
        assert!(grade_payload.get("scopes").is_none());
        assert!(grade_payload.get("vectorscope_cells").is_none());
        assert_eq!(grade_payload["shadow_red"], 0.25);
        execute(&mut app, &mut canvas);
        assert!(graded_out.is_file(), "graded output written to disk");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while app.operation.color_preview_rx.is_some() && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
            app.draw(&mut canvas);
        }
        let (image, scopes) = app.operation.color_frames.as_ref()
            .unwrap_or_else(|| panic!("Preview failed: {}", app.operation.color_preview_error));
        let delivered = fs::read(&graded_out).unwrap();
        let pixels = delivered.strip_prefix(b"P6\n4 2\n255\n").unwrap();
        for (preview, written) in image.rgba.chunks_exact(4).zip(pixels.chunks_exact(3)) {
            assert_eq!(&preview[..3], written);
        }
        assert!(image.rgba[16] > 0, "the black patch must show the red lift");
        assert_eq!((scopes.width, scopes.height), (1024, 640));
        app.action("op:color-view").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:color-close"));
        app.action("op:color-close").unwrap();

        let (grade_lines, _) = operation_result_lines(
            "color_scopes",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("grade formats readable lines");
        assert!(grade_lines[0].starts_with("Colour grading"), "{grade_lines:?}");
        assert!(grade_lines[0].contains("(1 frame)"), "{grade_lines:?}");
        assert!(grade_lines.iter().any(|l| l.starts_with("Output:")), "{grade_lines:?}");
        assert!(
            grade_lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "{grade_lines:?}"
        );
        // Multi-frame grade responses pluralize frames and include selected frame + timestamp.
        let multi_grade_lines = format_color_scopes_lines(&serde_json::json!({
            "action": "grade",
            "width": 1280,
            "height": 720,
            "frames": 5,
            "frame": 2,
            "timestamp_ms": 80,
            "workers": 4,
            "lut_intensity": 1.0,
        }));
        assert!(
            multi_grade_lines[0].contains("(5 frames, selected #2 @ 80 ms)"),
            "{multi_grade_lines:?}"
        );

        // Switching to export_lut strips source/lut/scopes and bakes a real .cube table.
        app.action("op:action:export_lut").unwrap();
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(lut_out.to_str().unwrap());
        app.action("op:field:lut_edge").unwrap();
        app.input("3");
        let export_payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(export_payload["action"], "export_lut");
        assert!(export_payload.get("source").is_none());
        assert!(export_payload.get("scopes").is_none());
        assert_eq!(export_payload["lut_edge"], 3);
        execute(&mut app, &mut canvas);
        assert!(lut_out.is_file(), "exported .cube written to disk");

        let (export_lines, _) = operation_result_lines(
            "color_scopes",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("export_lut formats readable lines");
        assert!(export_lines[0].starts_with("Cube LUT export"), "{export_lines:?}");
        assert!(export_lines[0].contains("3x3x3 (27 samples)"), "{export_lines:?}");
        assert!(
            export_lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "{export_lines:?}"
        );

        // Error formatting renders wrapped human-readable error lines with zero raw JSON.
        let (err_lines, _) = operation_result_lines(
            "color_scopes",
            None,
            "Error: The request carries bogus, which the colour grading operation does not read.",
        )
        .expect("color_scopes error formats wrapped lines");
        assert!(err_lines[0].starts_with("Error:"), "{err_lines:?}");
        assert!(
            err_lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "{err_lines:?}"
        );
    }

    #[test]
    fn clip_color_match_ui_controls_and_readable_results() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("clip-color-match-ui");
        let reference = data.path.join("reference.ppm");
        let target = data.path.join("target.ppm");
        let matched = data.path.join("matched.ppm");
        let mut warm = b"P6\n4 2\n255\n".to_vec();
        for (r, g, b) in [
            (220u8, 205u8, 185u8),
            (200, 185, 165),
            (170, 155, 135),
            (140, 125, 105),
            (230, 215, 195),
            (185, 170, 150),
            (160, 145, 125),
            (110, 95, 75),
        ] {
            warm.extend_from_slice(&[r, g, b]);
        }
        fs::write(&reference, warm).unwrap();
        let mut cool = b"P6\n4 2\n255\n".to_vec();
        for (r, g, b) in [
            (70u8, 85u8, 110u8),
            (60, 75, 100),
            (80, 95, 120),
            (50, 65, 90),
            (90, 105, 130),
            (55, 70, 95),
            (75, 90, 115),
            (45, 60, 85),
        ] {
            cool.extend_from_slice(&[r, g, b]);
        }
        fs::write(&target, cool).unwrap();

        // Live edits must win over saved defaults. Untouched controls still
        // inherit them, including settings specific to a different action.
        let defaults = serde_json::json!({
            "distribution_bins": 12, "analysis_frames": 2, "iterations": 3,
            "damping": 0.3, "contrast_damping": 0.2, "workers": 1, "lut_edge": 7
        });
        fs::write(
            data.path.join("studio.json"),
            serde_json::json!({"overrides":{"clip_color_match":defaults.to_string()}}).to_string(),
        ).unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:clip_color_match").unwrap();
        app.draw(&mut canvas);

        assert_eq!(app.operation.action, "analyze");
        assert_eq!(app.operation.clip_defaults["analysis_frames"], 2);
        assert_eq!(app.operation.clip_defaults["lut_edge"], 7);
        assert_eq!(app.operation.clip_defaults["workers"], 1);
        for action in [
            "op:action:analyze",
            "op:action:preview",
            "op:action:match",
            "op:action:export_lut",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == action),
                "missing action button {action}"
            );
        }

        // The panel's request carries the reference and the target the user named.
        app.action("op:field:reference").unwrap();
        app.input(reference.to_str().unwrap());
        app.action("op:list:targets").unwrap();
        app.action("op:cell:path").unwrap();
        app.input(target.to_str().unwrap());
        app.action("op:row").unwrap();
        app.action("op:row-close").unwrap();
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["action"], "analyze");
        assert_eq!(payload["reference"], reference.to_str().unwrap());
        assert_eq!(payload["targets"][0]["path"], target.to_str().unwrap());

        for (key, value) in [
            ("distribution_bins", "360"),
            ("analysis_frames", "300"),
            ("iterations", "70"),
            ("damping", "0.85"),
            ("contrast_damping", "0.5"),
        ] {
            app.action(&format!("op:field:{key}")).unwrap();
            app.input(value);
        }
        // The panel runs the real operation over the real pictures.
        execute(&mut app, &mut canvas);
        let (lines, label) = operation_result_lines(
            "clip_color_match",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("the match formats readable lines");
        let response = app.operation.last_response.as_ref().unwrap();
        assert_eq!(response["distribution_bins"], 360);
        assert_eq!(response["analysis_frames"], 300);
        assert_eq!(response["iterations"], 70);
        assert_eq!(response["damping"], 0.85);
        assert_eq!(response["contrast_damping"], 0.5);
        assert_eq!(response["workers"], 1);
        assert_eq!(label, "Match");
        assert!(lines[0].starts_with("Clip colour match"), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.starts_with("Reference:")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("Exposure")), "{lines:?}");
        let balance = &response["reference"]["signature"]["white_balance"];
        let expected = format!(
            "Balance R {:.3} G {:.3} B {:.3}",
            balance["red"].as_f64().unwrap(),
            balance["green"].as_f64().unwrap(),
            balance["blue"].as_f64().unwrap(),
        );
        assert!(lines.join(" ").contains(&expected), "{lines:?}");
        assert!(
            lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "must never render raw JSON: {lines:?}"
        );

        app.action("op:action:preview").unwrap();
        app.action("op:field:frame").unwrap();
        app.input("0");
        execute(&mut app, &mut canvas);
        let lines = format_clip_color_match_lines(app.operation.last_response.as_ref().unwrap());
        assert!(lines.iter().any(|l| l.contains("Frame 0") && l.contains("0 ms")), "{lines:?}");

        // The match action carries the output the user named and writes the picture.
        app.action("op:action:match").unwrap();
        app.action("op:field:output").unwrap();
        app.input(matched.to_str().unwrap());
        let payload: OperationValue =
            serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(payload["action"], "match");
        assert_eq!(payload["output"], matched.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(matched.exists(), "the panel's match must write the picture");
        let (lines, _) = operation_result_lines(
            "clip_color_match",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("the match formats readable lines");
        assert!(
            lines.iter().any(|l| l.starts_with("Matched clip:")),
            "{lines:?}"
        );
        assert!(lines.iter().any(|l| l.contains("1 frame")), "{lines:?}");
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|hit| hit.action == "op:fields:1"));
        if let Some(folder) = std::env::var_os("DISC_CLIP_MATCH_SNAPSHOTS") {
            let path = PathBuf::from(folder).join("clip-match.png");
            canvas.save_snapshot(path.to_str().unwrap(), "Clip colour match");
        }
        app.action("op:fields:1").unwrap();
        app.action("op:jobs:1").unwrap();
        app.draw(&mut canvas);
        for key in [
            "distribution_bins", "analysis_frames", "iterations",
            "damping", "contrast_damping", "workers",
        ] {
            let action = format!("op:field:{key}");
            assert!(app.hits.iter().any(|hit| hit.action == action), "{action}");
        }
        assert!(app.hits.iter().any(|hit| hit.action == "op:choice:output_depth:16"));
        if let Some(folder) = std::env::var_os("DISC_CLIP_MATCH_SNAPSHOTS") {
            let path = PathBuf::from(folder).join("clip-controls.png");
            canvas.save_snapshot(path.to_str().unwrap(), "Clip colour match controls");
        }
        app.action("op:fields:0").unwrap();
        app.action("op:jobs:0").unwrap();

        app.action("op:action:export_lut").unwrap();
        app.operation.output.clear();
        let table = data.path.join("match.cube");
        app.action("op:field:output").unwrap();
        app.input(table.to_str().unwrap());
        app.action("op:field:lut_edge").unwrap();
        app.input("5");
        execute(&mut app, &mut canvas);
        assert!(fs::read_to_string(table).unwrap().contains("LUT_3D_SIZE 5"));
    }

    #[test]
    fn color_scopes_execute_payload_parse_error_and_traversal_clear_stale_success() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("color-scopes-ui-stale-clear");
        let src = data.path.join("bars.ppm");
        let mut ppm = b"P6\n2 2\n255\n".to_vec();
        ppm.extend_from_slice(&[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255]);
        fs::write(&src, ppm).unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:color_scopes").unwrap();
        app.draw(&mut canvas);

        // 1. Run a valid measure first so last_response holds a real success receipt.
        app.action("op:field:source").unwrap();
        app.input(src.to_str().unwrap());
        app.action("op:field:vectorscope_cells").unwrap();
        app.input("16");
        execute(&mut app, &mut canvas);
        assert!(app.operation.last_response.is_some());
        app.operation.preview = Some(data.path.join("prior.mp4"));
        let (ok_lines, _) = operation_result_lines(
            "color_scopes",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("initial measure succeeds");
        assert!(ok_lines[0].starts_with("Colour scopes"), "{ok_lines:?}");

        // 2. Enter non-numeric "abc" into vectorscope_cells and click Run:
        //    prior last_response and preview MUST be cleared before payload() returns early.
        app.operation.fields.insert("vectorscope_cells".into(), String::new());
        app.action("op:field:vectorscope_cells").unwrap();
        app.input("abc");
        app.action("op:execute").unwrap();
        app.draw(&mut canvas);

        assert!(
            app.operation.last_response.is_none(),
            "last_response must clear on payload parse failure"
        );
        assert!(
            app.operation.preview.is_none(),
            "preview must clear on payload parse failure"
        );
        assert!(
            app.operation.result.starts_with("Error:")
                && app.operation.result.contains("vectorscope_cells"),
            "expected parse error in result, got {:?}",
            app.operation.result
        );
        let (err_lines, _) = operation_result_lines(
            "color_scopes",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("parse error formats clean Error lines");
        assert!(
            err_lines[0].starts_with("Error:") && err_lines[0].contains("vectorscope_cells"),
            "stale success text was not cleared: {err_lines:?}"
        );
        assert!(
            err_lines.iter().all(|l| !l.starts_with("Colour scopes")),
            "stale Colour scopes header remained visible: {err_lines:?}"
        );

        // 3. GUI export_lut also refuses parent-directory traversal paths before writing.
        app.action("op:action:export_lut").unwrap();
        for bad_out in ["../../evil.cube", "/tmp/foo/../../evil2.cube"] {
            app.operation.output.clear();
            app.action("op:field:output").unwrap();
            app.input(bad_out);
            execute(&mut app, &mut canvas);
            assert!(app.operation.last_response.is_none());
            assert!(
                app.operation.result.starts_with("Error:")
                    && app.operation.result.contains(".."),
                "GUI must refuse {bad_out}: {}",
                app.operation.result
            );
            assert!(!std::path::Path::new(bad_out).exists());
        }
    }

    #[test]
    fn format_captions_lines_renders_human_readable_summary_for_all_actions() {
        let samples = [
            serde_json::json!({
                "action": "report",
                "format": "srt",
                "source": "/tmp/movie.srt",
                "cues": 5,
                "characters": 180,
                "first_start_ms": 1000,
                "last_end_ms": 24000,
                "overlaps": [{"earlier": 0, "later": 1}],
                "frame_rates": {
                    "source": {"label": "29.97"},
                    "target": {"label": "25"}
                },
                "layout": {
                    "columns": 42,
                    "max_lines": 2,
                    "over_max_lines": 1,
                    "outside_safe_area": 0
                }
            }),
            serde_json::json!({
                "action": "convert",
                "format": "vtt",
                "source": "/tmp/in.srt",
                "output": "/tmp/out.vtt",
                "cues": 5,
                "extra": {}
            }),
            serde_json::json!({
                "action": "conform",
                "format": "srt",
                "source": "/tmp/in.srt",
                "output": "/tmp/out.srt",
                "cues": 5,
                "extra": {"from": {"label": "29.97"}, "to": {"label": "25"}}
            }),
            serde_json::json!({
                "action": "shift",
                "format": "srt",
                "source": "/tmp/in.srt",
                "output": "/tmp/out.srt",
                "cues": 5,
                "extra": {"offset_ms": 250}
            }),
            serde_json::json!({
                "action": "fix_overlaps",
                "format": "srt",
                "source": "/tmp/in.srt",
                "output": "/tmp/out.srt",
                "cues": 4,
                "extra": {"policy": "merge", "overlaps": [{"earlier": 0, "later": 1}], "resolved_to": 4}
            }),
            serde_json::json!({
                "action": "layout",
                "format": "srt",
                "source": "/tmp/in.srt",
                "output": "/tmp/out.srt",
                "cues": 7,
                "extra": {"columns": 20, "max_lines": 1, "split_cues": 2}
            }),
            serde_json::json!({
                "action": "decode_cea",
                "format": "srt",
                "source": "/tmp/broadcast.ts",
                "output": "/tmp/cc1.srt",
                "cues": 2,
                "extra": {"cea": "608", "channel": 1, "packets": 8}
            }),
            serde_json::json!({
                "action": "decode_cea",
                "format": "mcc",
                "source": "/tmp/broadcast.ts",
                "output": "/tmp/dtv.mcc",
                "cues": 3,
                "extra": {"cea": "708", "services": 4}
            }),
        ];
        for sample in &samples {
            let (lines, heading) = operation_result_lines("captions", Some(sample), "")
                .expect("captions result formats human-readable lines");
            assert_eq!(heading, "Details");
            assert!(!lines.is_empty(), "{sample}");
            for line in &lines {
                assert!(
                    !line.contains('{') && !line.contains('}'),
                    "captions formatter leaked raw JSON: {line:?}"
                );
            }
        }
        let report_lines = format_captions_lines(&samples[0]);
        assert!(report_lines[0].contains("Caption report"), "{report_lines:?}");
        assert!(
            report_lines.iter().any(|l| l.contains("00:00:01.000 -> 00:00:24.000")),
            "{report_lines:?}"
        );
        let cea708_lines = format_captions_lines(&samples[7]);
        assert!(cea708_lines[0].contains("Decoded CEA-708"), "{cea708_lines:?}");
    }

    #[test]
    fn transport_rist_operations_tab_exposes_controls_executes_inspect_and_hides_passphrase() {
        let _lock = crate::overrides::test_env_lock();
        crate::overrides::clear_cli_overrides();
        let _data = crate::overrides::TestDataDir::new("transport-rist-ops-tab");

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.draw(&mut canvas);

        let index = operation_names()
            .iter()
            .position(|name| *name == "transport_rist")
            .expect("transport_rist listed in Operations");
        let target_page = index / 4;
        for step in 1..=target_page {
            app.action(&format!("op:page:{step}")).unwrap();
        }
        app.action("op:kind:transport_rist").unwrap();
        app.draw(&mut canvas);
        assert_eq!(app.operation.kind, "transport_rist");
        assert_eq!(app.operation.action, "inspect");
        assert_eq!(app.operation.role, "caller");

        for expected in [
            "op:action:send",
            "op:action:receive",
            "op:action:listen",
            "op:action:live-send",
            "op:action:live-receive",
            "op:action:inspect",
            "op:role:caller",
            "op:role:listener",
            "op:role:rendezvous",
        ] {
            assert!(
                app.hits.iter().any(|h| h.action == expected),
                "missing transport_rist button {expected}"
            );
        }

        let secret = "gui_rist_secret_token_9988";
        app.action("op:choice:profile:main").unwrap();
        app.action("op:choice:encryption:aes256").unwrap();
        app.action("op:field:passphrase").unwrap();
        app.input(secret);
        app.action("op:field:url").unwrap();
        app.input("rist://127.0.0.1:1968?buffer=180");
        execute(&mut app, &mut canvas);

        assert!(
            !app.operation.result.contains(secret),
            "GUI result must never expose RIST passphrase"
        );
        let (lines, heading) = operation_result_lines(
            "transport_rist",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("transport_rist renders formatted lines");
        assert_eq!(heading, "Transport");
        assert!(lines[0].contains("RIST inspect"), "lines={lines:?}");
        assert!(lines[0].contains("aes256"), "lines={lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("180 ms")),
            "lines should show configured buffer_ms: {lines:?}"
        );

        // Verify stats action renders truthful 'unknown' link quality when zero packets observed.
        app.action("op:action:stats").unwrap();
        execute(&mut app, &mut canvas);
        let (stats_lines, _) = operation_result_lines(
            "transport_rist",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("transport_rist stats renders formatted lines");
        assert!(
            stats_lines.iter().any(|l| l.contains("Quality: unknown")),
            "empty RIST stats in UI must display Quality: unknown, got: {stats_lines:?}"
        );
    }

    #[test]
    fn radio_recorder_and_podcast_manager_operations_ui_render_and_execute_cleanly() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("radio-podcast-ui");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("cfg:set:radio.output_format:m4b").unwrap();
        app.action("cfg:set:podcast.output_format:m4b").unwrap();
        app.action("operations_page").unwrap();

        // 1. Radio recorder: select kind, add station, check status, render panel & verify hits.
        app.action("op:kind:radio_recorder").unwrap();
        assert_eq!(app.operation.kind, "radio_recorder");
        app.action("op:action:station_add").unwrap();
        app.action("op:field:id").unwrap();
        app.input("ui-jazz-fm");
        app.action("op:field:name").unwrap();
        app.input("UI Jazz Horizon");
        app.action("op:field:url").unwrap();
        app.input("http://127.0.0.1:9/stream");
        app.action("op:field:genre").unwrap();
        app.input("Jazz");
        execute(&mut app, &mut canvas);
        let add_resp = app.operation.last_response.as_ref().expect("station_add response");
        assert_eq!(add_resp["station"]["id"], "ui-jazz-fm", "{}", app.operation.result);
        let (add_lines, _) = operation_result_lines(
            "radio_recorder",
            Some(add_resp),
            &app.operation.result,
        )
        .expect("radio_recorder station_add formatted lines");
        assert!(add_lines.iter().any(|l| l.contains("UI Jazz Horizon")), "{add_lines:?}");
        assert!(add_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{add_lines:?}");

        app.action("op:action:record_multi").unwrap();
        app.action("op:field:station_ids").unwrap();
        app.input("ui-jazz-fm, second-station");
        let multi: OperationValue = serde_json::from_str(&app.operation.payload().unwrap()).unwrap();
        assert_eq!(multi["station_ids"], serde_json::json!(["ui-jazz-fm", "second-station"]));
        assert_eq!(multi["action"], "record_multi");
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        let status_resp = app.operation.last_response.as_ref().expect("radio status response");
        assert_eq!(status_resp["stations_count"], 1, "{status_resp}");
        assert_eq!(status_resp["output_format"], "m4b", "{status_resp}");
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:action:station_add"));
        assert!(app.hits.iter().any(|h| h.action == "op:action:record_station"));
        assert!(app.hits.iter().any(|h| h.action == "op:action:schedule_add"));
        assert!(app.hits.iter().any(|h| h.action == "op:action:wishlist_add"));
        assert!(canvas.data().iter().any(|&b| b != 0), "radio canvas must not be blank");
        if let Some(dir) = std::env::var_os("RADIO_PODCAST_PANEL_SNAPSHOT_DIR") {
            let dir = std::path::PathBuf::from(dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("radio-recorder-panel.png"),
                crate::snapshot_png::encode(1200, 750, canvas.data(), &[]),
            )
            .unwrap();
        }

        // 2. Podcast manager: select kind, run status, render panel & verify hits and lines.
        app.action("op:kind:podcast_manager").unwrap();
        assert_eq!(app.operation.kind, "podcast_manager");
        app.action("op:action:status").unwrap();
        execute(&mut app, &mut canvas);
        let pod_resp = app.operation.last_response.as_ref().expect("podcast status response");
        assert_eq!(pod_resp["subscriptions_count"], 0, "{pod_resp}");
        assert_eq!(pod_resp["output_format"], "m4b", "{pod_resp}");
        let (pod_lines, _) = operation_result_lines(
            "podcast_manager",
            Some(pod_resp),
            &app.operation.result,
        )
        .expect("podcast_manager status formatted lines");
        assert!(pod_lines.iter().any(|l| l.contains("Podcast manager")), "{pod_lines:?}");
        assert!(pod_lines.iter().all(|l| !l.trim_start().starts_with('{')), "{pod_lines:?}");

        app.action("op:action:subscribe").unwrap();
        app.draw(&mut canvas);
        assert!(app.hits.iter().any(|h| h.action == "op:action:subscribe"));
        assert!(app.hits.iter().any(|h| h.action == "op:action:download_episode"));
        assert!(app.hits.iter().any(|h| h.action == "op:action:schedule_set"));
        assert!(app.hits.iter().any(|h| h.action == "op:field:feed_url"));
        assert!(canvas.data().iter().any(|&b| b != 0), "podcast canvas must not be blank");
        if let Some(dir) = std::env::var_os("RADIO_PODCAST_PANEL_SNAPSHOT_DIR") {
            let dir = std::path::PathBuf::from(dir);
            fs::create_dir_all(&dir).unwrap();
            fs::write(
                dir.join("podcast-manager-panel.png"),
                crate::snapshot_png::encode(1200, 750, canvas.data(), &[]),
            )
            .unwrap();
        }
    }

    #[test]
    fn timecode_slate_gui_respects_live_overrides_and_formats_results_and_errors() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("timecode-slate-ui-e2e");
        let src = data.path.join("frame.ppm");
        let mut ppm = b"P6\n160 90\n255\n".to_vec();
        for _ in 0..(160 * 90) {
            ppm.extend_from_slice(&[30, 50, 70]);
        }
        fs::write(&src, ppm).unwrap();

        // Persist a saved registry setting and operation default that MUST be
        // overridden by the user's live GUI selection.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"timecode_slate.timecode_position":"top_right","timecode_slate":"{\"timecode_position\":\"top_right\",\"slate_title\":\"SAVED\"}"}}"#,
        )
        .unwrap();

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:timecode_slate").unwrap();
        app.draw(&mut canvas);

        assert_eq!(app.operation.action, "burn");
        for action in ["op:action:burn", "op:action:slate", "op:action:guides"] {
            assert!(
                app.hits.iter().any(|h| h.action == action),
                "missing timecode_slate action button {action}"
            );
        }

        // 1. Running without burn_in=true refuses cleanly and formats wrapped Error lines.
        let refused_out = data.path.join("refused.ppm");
        app.action("op:field:source").unwrap();
        app.input(src.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(refused_out.to_str().unwrap());
        execute(&mut app, &mut canvas);
        assert!(!refused_out.exists());
        let (err_lines, label) = operation_result_lines(
            "timecode_slate",
            app.operation.last_response.as_ref(),
            &app.operation.result,
        )
        .expect("timecode_slate error formats wrapped lines");
        assert_eq!(label, "Details");
        assert!(err_lines[0].starts_with("Error:"), "{err_lines:?}");
        assert!(
            err_lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "error must not leak raw JSON: {err_lines:?}"
        );

        // 2. Enabling burn_in=true and explicitly picking timecode_position=bottom_left
        // overrides studio.json's saved top_right, writes the file, and formats Details.
        let out = data.path.join("gui-burned.ppm");
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(out.to_str().unwrap());
        app.action("op:toggle:burn_in").unwrap();
        app.action("op:choice:timecode_position:bottom_left").unwrap();
        app.action("op:choice:output_depth:16").unwrap();
        execute(&mut app, &mut canvas);
        assert!(out.is_file(), "GUI timecode_slate burn must write output file");
        let resp = app
            .operation
            .last_response
            .as_ref()
            .expect("GUI timecode_slate burn must record structured response");
        assert_eq!(
            resp["timecode_position"], "bottom_left",
            "live GUI choice must override persisted top_right setting"
        );
        assert_eq!(resp["bit_depth"], 16);
        let (ok_lines, ok_label) = operation_result_lines(
            "timecode_slate",
            Some(resp),
            &app.operation.result,
        )
        .expect("timecode_slate result formats readable lines");
        assert_eq!(ok_label, "Details");
        assert!(
            ok_lines[0].contains("Timecode burn-in") && ok_lines[0].contains("16-bit"),
            "{ok_lines:?}"
        );

        // 3. Execution device + CPU fallback, encoding controls, and descriptive report_error format cleanly.
        let synthetic_video_resp = serde_json::json!({
            "action": "burn",
            "source": "/tmp/in.mp4",
            "output": "/tmp/out.mp4",
            "output_format": "mp4",
            "codec": "h264",
            "rate_control": "crf",
            "quality": 26,
            "bitrate_kbps": 180,
            "gop": 4,
            "bit_depth": 8,
            "width": 160,
            "height": 128,
            "frames": 3,
            "frame_rate": "25/1",
            "drop_frame": false,
            "first_timecode": "00:00:00:00",
            "last_timecode": "00:00:00:02",
            "execution_device": "cpu:0",
            "execution_engine": "owned-h264-dct-cavlc",
            "fallback_used": true,
            "report_written": false,
            "report_error": "The report directory /missing does not exist or is inaccessible",
        });
        let video_lines = format_timecode_slate_lines(&synthetic_video_resp);
        assert!(
            video_lines.iter().any(|l| l.contains("Rate control: crf")
                && l.contains("Quality: 26")
                && l.contains("Bitrate: 180 kbps")
                && l.contains("GOP: 4 frames")),
            "GUI Details must format rate_control, quality, bitrate, and GOP: {video_lines:?}"
        );
        assert!(
            video_lines
                .iter()
                .any(|l| l.contains("Device: cpu:0") && l.contains("CPU fallback")),
            "GUI Details must format actual execution device and CPU fallback: {video_lines:?}"
        );
        assert!(
            video_lines
                .iter()
                .any(|l| l.contains("Report could not be saved:")),
            "GUI Details must format descriptive report_error separately: {video_lines:?}"
        );

        // 4. Video encoding controls appear on `burn`, hide on `slate`/`guides`,
        // and wire live GUI edits into a real MP4 video burn.
        let burn_keys: Vec<&str> = app
            .operation
            .visible_fields()
            .into_iter()
            .map(|s| s.split(':').next().unwrap_or(""))
            .collect();
        for key in ["codec", "bitrate_kbps", "rate_control", "quality", "gop"] {
            assert!(
                burn_keys.contains(&key),
                "burn action must expose encoding control {key}: {burn_keys:?}"
            );
        }
        app.action("op:action:slate").unwrap();
        let slate_keys: Vec<&str> = app
            .operation
            .visible_fields()
            .into_iter()
            .map(|s| s.split(':').next().unwrap_or(""))
            .collect();
        for key in ["codec", "bitrate_kbps", "rate_control", "quality", "gop"] {
            assert!(
                !slate_keys.contains(&key),
                "slate action must hide video-only control {key}: {slate_keys:?}"
            );
        }
        app.action("op:action:burn").unwrap();

        let src_mp4 = data.path.join("gui-video-src.mp4");
        {
            let topo = crate::media_pipeline::active_topology(false);
            let mut cfg = crate::media_pipeline::h264::H264EncoderConfig::new(160, 128, 25, 1000);
            cfg.rate_control = crate::media_pipeline::h264::RateControlMode::Crf { crf: 18 };
            let mut enc = crate::media_pipeline::h264::RealH264Encoder::with_config(cfg);
            let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
                &src_mp4,
                160,
                128,
                25,
                &crate::media_pipeline::MediaTags::default(),
                &[],
            )
            .unwrap();
            writer.set_picture_rate(1000, 40).unwrap();
            writer.set_video_config(enc.avcc_record());
            let y = vec![96u8; 160 * 128];
            let u = vec![128u8; 80 * 64];
            let v = vec![128u8; 80 * 64];
            for idx in 0..4u64 {
                let (sample, _) = enc.encode_yuv420p(&topo, &y, &u, &v, idx * 40_000, idx == 0);
                writer
                    .write_video_sample(&sample.avcc_sample, sample.keyframe)
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        let gui_video_out = data.path.join("gui-video-burned.mp4");
        app.operation.source.clear();
        app.action("op:field:source").unwrap();
        app.input(src_mp4.to_str().unwrap());
        app.operation.output.clear();
        app.action("op:field:output").unwrap();
        app.input(gui_video_out.to_str().unwrap());
        app.action("op:choice:output_depth:source").unwrap();
        app.action("op:choice:codec:h264").unwrap();
        app.action("op:choice:rate_control:crf").unwrap();
        app.action("op:field:quality").unwrap();
        app.input("28");
        app.action("op:field:bitrate_kbps").unwrap();
        app.input("180");
        app.action("op:field:gop").unwrap();
        app.input("2");
        execute(&mut app, &mut canvas);
        assert!(gui_video_out.is_file(), "GUI video burn must write MP4 output");
        let vresp = app
            .operation
            .last_response
            .as_ref()
            .expect("GUI video burn records structured response");
        assert_eq!(vresp["codec"], "h264");
        assert_eq!(vresp["rate_control"], "crf");
        assert_eq!(vresp["quality"], 28);
        assert_eq!(vresp["bitrate_kbps"], 180);
        assert_eq!(vresp["gop"], 2);
    }

    #[test]
    fn interchange_atoms_gui_requests_work_with_saved_single_form_defaults_on_real_mp4() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("interchange-gui-timecode");
        let ppm = data.path.join("src.ppm");
        let mut bytes = b"P6\n64 32\n255\n".to_vec();
        for y in 0..32u8 {
            for x in 0..64u8 {
                bytes.extend_from_slice(&[x.wrapping_mul(4), y.wrapping_mul(8), 64]);
            }
        }
        std::fs::write(&ppm, bytes).unwrap();
        let movie = data.path.join("gui-source.mp4");
        crate::engine_cli::operation(
            "photo_slideshow",
            &serde_json::json!({
                "images": [ppm],
                "output": movie,
                "width": 64,
                "height": 32,
                "fps": 24,
                "duration_ms": 200
            })
            .to_string(),
        )
        .unwrap();

        // Save flat timecode + nested pixel aspect ratio defaults via the Settings tab,
        // and verify mixed nested/flat defaults are rejected without altering studio.json.
        let mut app = App::new(start(true));
        app.action(
            r#"cfg:set:interchange_atoms:{"timecode_rate":"24","timecode_hours":1,"pixel_aspect_ratio":{"horizontal":4,"vertical":3}}"#,
        )
        .unwrap();
        let studio_path = data.path.join("studio.json");
        let saved_bytes = std::fs::read(&studio_path).unwrap();
        assert!(app
            .action(
                r#"cfg:set:interchange_atoms:{"timecode":{"rate":"24","hours":1},"timecode_hours":2}"#,
            )
            .is_err());
        assert_eq!(std::fs::read(&studio_path).unwrap(), saved_bytes);

        // 1. GUI request omitting timecode/PAR inherits the saved single forms cleanly.
        app.action("operations_page").unwrap();
        app.action("op:kind:interchange_atoms").unwrap();
        let inherited = data.path.join("gui-inherited.mp4");
        app.action("op:field:source").unwrap();
        app.input(movie.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(inherited.to_str().unwrap());
        app.action("op:field:track_name").unwrap();
        app.input("Inherited");
        let payload = app.operation.payload().unwrap();
        let res = crate::engine_cli::gui_operation("interchange_atoms", &payload).unwrap();
        assert_eq!(res["atoms"]["timecode"]["rate"], "24");
        assert_eq!(res["atoms"]["timecode"]["hours"], 1);
        assert_eq!(res["horizontal"], 4);
        assert_eq!(res["vertical"], 3);
        assert_eq!(res["atoms"]["track_name"], "Inherited");

        // 2. GUI request setting nested timecode + flat horizontal/vertical overrides
        // the saved alternate forms cleanly without colliding into a mixed-form error.
        let overridden = data.path.join("gui-overridden.mp4");
        let mut app2 = App::new(start(true));
        app2.action("operations_page").unwrap();
        app2.action("op:kind:interchange_atoms").unwrap();
        app2.action("op:field:source").unwrap();
        app2.input(movie.to_str().unwrap());
        app2.action("op:field:output").unwrap();
        app2.input(overridden.to_str().unwrap());
        app2.action("op:choice:timecode_rate:29.97").unwrap();
        app2.action("op:field:timecode_hours").unwrap();
        app2.input("2");
        app2.action("op:field:horizontal").unwrap();
        app2.input("16");
        app2.action("op:field:vertical").unwrap();
        app2.input("9");
        let payload2 = app2.operation.payload().unwrap();
        let res2 = crate::engine_cli::gui_operation("interchange_atoms", &payload2).unwrap();
        assert_eq!(res2["atoms"]["timecode"]["rate"], "29.97");
        assert_eq!(res2["atoms"]["timecode"]["hours"], 2);
        assert_eq!(res2["horizontal"], 16);
        assert_eq!(res2["vertical"], 9);
    }

    #[test]
    fn premiere_ingest_gui_accepts_preset_and_arbitrary_rational_frame_rates() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("premiere-ingest-gui-fps");
        let ppm = data.path.join("src.ppm");
        let mut bytes = b"P6\n64 32\n255\n".to_vec();
        for y in 0..32u8 {
            for x in 0..64u8 {
                bytes.extend_from_slice(&[x.wrapping_mul(4), y.wrapping_mul(8), 64]);
            }
        }
        std::fs::write(&ppm, bytes).unwrap();
        let movie = data.path.join("gui-ingest-source.mp4");
        crate::engine_cli::operation(
            "photo_slideshow",
            &serde_json::json!({
                "images": [ppm],
                "output": movie,
                "width": 64,
                "height": 32,
                "fps": 24,
                "duration_ms": 500
            })
            .to_string(),
        )
        .unwrap();

        // Settings tab accepts arbitrary rational rates AND cycles preset choices.
        let mut app = App::new(start(true));
        app.action("cfg:set:premiere_ingest.frame_rate:12.5").unwrap();
        assert_eq!(
            app.studio_settings
                .get_text("premiere_ingest.frame_rate")
                .unwrap(),
            "12.5"
        );
        app.action("cfg:set:premiere_ingest.frame_rate:24000/1001")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_text("premiere_ingest.frame_rate")
                .unwrap(),
            "24000/1001"
        );
        assert!(app.action("cfg:set:premiere_ingest.frame_rate:0").is_err());
        assert!(app.action("cfg:set:premiere_ingest.frame_rate:-12.5").is_err());
        assert!(app.action("cfg:set:premiere_ingest.frame_rate:nan").is_err());
        app.action("cfg:cycle:premiere_ingest.frame_rate").unwrap();
        assert_eq!(
            app.studio_settings
                .get_text("premiere_ingest.frame_rate")
                .unwrap(),
            crate::premiere_ingest::FRAME_RATE_CHOICES[0]
        );

        // Operations panel: select preset choice via op:choice:frame_rate:...
        app.action("operations_page").unwrap();
        app.action("op:kind:premiere_ingest").unwrap();
        app.action("op:action:plan").unwrap();
        app.action("op:field:input").unwrap();
        app.input(movie.to_str().unwrap());
        app.action("op:choice:frame_rate:23.976").unwrap();
        let payload_preset = app.operation.payload().unwrap();
        let res_preset =
            crate::engine_cli::gui_operation("premiere_ingest", &payload_preset).unwrap();
        assert_eq!(res_preset["frame_rate"], "24000/1001");

        // Operations panel: enter arbitrary decimal and fractional rates via op:field:frame_rate.
        for (typed, expected_key) in [("12.5", "25/2"), ("24000/1001", "24000/1001")] {
            app.operation.fields.remove("frame_rate");
            app.action("op:field:frame_rate").unwrap();
            app.input(typed);
            let payload = app.operation.payload().unwrap();
            let res = crate::engine_cli::gui_operation("premiere_ingest", &payload).unwrap();
            assert_eq!(res["frame_rate"], expected_key, "typed={typed}: {res}");
        }

        // Operations panel refuses invalid frame rates cleanly.
        for bad in ["0", "-5", "nan", "inf", "24/0", "twelve"] {
            app.operation.fields.remove("frame_rate");
            app.action("op:field:frame_rate").unwrap();
            app.input(bad);
            assert!(
                app.operation.payload().is_err(),
                "GUI must refuse invalid frame rate {bad:?}"
            );
        }
    }

    #[test]
    fn premiere_ingest_gui_configures_mkv_metadata_limit_and_lifts_in_yolo() {
        use crate::media_pipeline::compute::ComputeTopology;
        use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
        use crate::media_pipeline::mkv::{write_mkv, MkvPacket, MkvVideoTrack};
        use crate::media_pipeline::types::MemoryPolicy;

        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("premiere-ingest-gui-mkv-limit");
        let mkv_path = data.path.join("gui-meta.mkv");

        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut cfg = H264EncoderConfig::new(64, 32, 25, 1_000);
        cfg.keyframe_interval = 25;
        let mut enc = RealH264Encoder::with_config(cfg);
        let y = vec![96u8; 64 * 32];
        let u = vec![128u8; 32 * 16];
        let v = vec![128u8; 32 * 16];
        let (coded, _) = enc.encode_yuv420p(&topo, &y, &u, &v, 0, true);
        let video_spec = MkvVideoTrack {
            codec_id: "V_MPEG4/ISO/AVC".to_owned(),
            codec_private: enc.avcc_record(),
            width: 64,
            height: 32,
            fps: (25, 1),
            packets: vec![MkvPacket {
                timestamp_ms: 0,
                duration_ms: 40,
                keyframe: true,
                data: coded.avcc_sample,
            }],
        };
        write_mkv(&mkv_path, Some(&video_spec), &[]).unwrap();

        // Settings tab configures premiere_ingest.mkv_metadata_limit_bytes and rejects negatives.
        let mut app = App::new(start(true));
        assert!(app
            .action("cfg:set:premiere_ingest.mkv_metadata_limit_bytes:-1")
            .is_err());
        app.action("cfg:set:premiere_ingest.mkv_metadata_limit_bytes:32")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_int("premiere_ingest.mkv_metadata_limit_bytes")
                .unwrap(),
            32
        );
        app.action("cfg:set:premiere_ingest.mkv_metadata_limit_bytes:0")
            .unwrap();
        assert_eq!(
            app.studio_settings
                .get_int("premiere_ingest.mkv_metadata_limit_bytes")
                .unwrap(),
            0
        );

        // Operations panel enforces configured limit in Standard mode and lifts it in YOLO mode.
        app.action("operations_page").unwrap();
        app.action("op:kind:premiere_ingest").unwrap();
        app.action("op:action:analyze").unwrap();
        app.action("op:field:input").unwrap();
        app.input(mkv_path.to_str().unwrap());
        app.action("op:choice:resource_mode:standard").unwrap();
        app.action("op:field:mkv_metadata_limit_bytes").unwrap();
        app.input("16");
        let payload_refused = app.operation.payload().unwrap();
        let err = crate::engine_cli::gui_operation("premiere_ingest", &payload_refused)
            .expect_err("16-byte limit must refuse MKV Tracks element");
        assert!(err.contains("16-byte limit"), "{err}");

        // Switching to YOLO mode in the GUI lifts the 16-byte limit.
        app.action("op:choice:resource_mode:yolo").unwrap();
        let payload_yolo = app.operation.payload().unwrap();
        let res_yolo =
            crate::engine_cli::gui_operation("premiere_ingest", &payload_yolo).unwrap();
        assert_eq!(res_yolo["frames"], 1);

        // Setting 0 in Standard mode also lifts the limit.
        app.action("op:choice:resource_mode:standard").unwrap();
        app.operation.fields.remove("mkv_metadata_limit_bytes");
        app.action("op:field:mkv_metadata_limit_bytes").unwrap();
        app.input("0");
        let payload_zero = app.operation.payload().unwrap();
        let res_zero =
            crate::engine_cli::gui_operation("premiere_ingest", &payload_zero).unwrap();
        assert_eq!(res_zero["frames"], 1);

        // Status formatting shows the Matroska metadata limit cleanly.
        app.action("op:action:status").unwrap();
        app.action("op:choice:resource_mode:yolo").unwrap();
        let status_payload = app.operation.payload().unwrap();
        let status_res =
            crate::engine_cli::gui_operation("premiere_ingest", &status_payload).unwrap();
        let lines = format_premiere_ingest_lines(&status_res);
        assert!(
            lines.iter().any(|l| l.contains("MKV metadata: uncapped")),
            "{lines:?}"
        );
    }

    #[test]
    fn jpeg2000_operations_panel_wires_widget_declaration_and_actions() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("jpeg2000-widget-ui");
        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1280, 820);

        // 1. Validate shipped .dzv3 widget declaration & switch to jpeg2000 in Operations.
        crate::jpeg2000_widgets::validate_shipped_declaration().unwrap();
        app.action("operations_page").unwrap();
        app.action("op:kind:jpeg2000").unwrap();
        assert_eq!(app.operation.kind, "jpeg2000");

        // 2. Initial unprobed readout comes directly from jpeg2000_widgets::from_config.
        let (init_lines, init_title) = operation_result_lines("jpeg2000", None, "")
            .expect("jpeg2000 must render initial unprobed widget readout");
        assert_eq!(init_title, "Readout");
        let init_joined = init_lines.join("\n");
        assert!(init_joined.contains("State: unprobed"), "{init_joined}");
        assert!(init_joined.contains("[Structure]"), "{init_joined}");
        assert!(init_joined.contains("[Precision]"), "{init_joined}");
        assert!(init_joined.contains("[Cleanliness]"), "{init_joined}");

        // 3. Painting the Operations panel exposes both declared widget buttons as hit targets.
        app.draw(&mut canvas);
        for cmd in crate::jpeg2000_widgets::JPEG2000_WIDGET_COMMANDS {
            let expected = format!("op:jpeg2000:{cmd}");
            assert!(
                app.hits.iter().any(|h| h.action == expected),
                "Operations panel missing declared jpeg2000 widget button {expected}"
            );
        }

        // 4. Write a real 12-bit RGBA lossless JP2 file and trigger both declared widget commands.
        let img = crate::jpeg2000::J2kImage {
            width: 32,
            height: 24,
            components: (0..4)
                .map(|c| crate::jpeg2000::Component {
                    width: 32,
                    height: 24,
                    bit_depth: 12,
                    signed: false,
                    xrsiz: 1,
                    yrsiz: 1,
                    role: if c == 3 {
                        crate::jpeg2000::ChannelRole::Alpha
                    } else {
                        crate::jpeg2000::ChannelRole::Color((c + 1) as u16)
                    },
                    samples: (0..32 * 24)
                        .map(|i| ((i * (c + 3) * 17) % 4096) as i64)
                        .collect(),
                })
                .collect(),
            color_space: crate::jpeg2000::ColorSpace::Srgb,
        };
        let jp2_bytes =
            crate::jpeg2000::encode_jp2(&img, &crate::jpeg2000::CodestreamEncodeParams::default())
                .unwrap();
        let jp2_path = data.path.join("sample_12bit_rgba.jp2");
        std::fs::write(&jp2_path, &jp2_bytes).unwrap();

        app.operation.source = jp2_path.to_string_lossy().into_owned();
        app.action("op:jpeg2000:probe_media").unwrap();
        wait_for_operation(&mut app, &mut canvas);
        assert_eq!(app.operation.action, "probe");
        assert!(
            app.operation.result.contains("State: lossless"),
            "probe_media should bind lossless state: {}",
            app.operation.result
        );
        assert!(
            app.operation.result.contains("[Structure]")
                && app.operation.result.contains("[Precision]")
                && app.operation.result.contains("[Cleanliness]"),
            "probe_media should bind all 3 contracts: {}",
            app.operation.result
        );
        assert!(
            app.operation.result.contains("12u/12u/12u/12u"),
            "probe_media must report exact 12-bit RGBA precision: {}",
            app.operation.result
        );

        app.action("op:jpeg2000:verify_roundtrip").unwrap();
        wait_for_operation(&mut app, &mut canvas);
        assert_eq!(app.operation.action, "verify");
        assert!(
            app.operation.result.contains("clean playback-only"),
            "verify_roundtrip must report clean playback-only metadata: {}",
            app.operation.result
        );

        // 5. Scoped failure (missing source) reports State: unavailable locally without
        // breaking subsequent valid operations.
        app.operation.source = data.path.join("does-not-exist.jp2").to_string_lossy().into_owned();
        app.action("op:jpeg2000:probe_media").unwrap();
        wait_for_operation(&mut app, &mut canvas);
        let (err_lines, _) = operation_result_lines("jpeg2000", None, &app.operation.result)
            .expect("error readout must format via jpeg2000_widgets");
        let err_joined = err_lines.join("\n");
        assert!(err_joined.contains("State: unavailable"), "{err_joined}");

        // Recovery on valid source works immediately after scoped failure.
        app.operation.source = jp2_path.to_string_lossy().into_owned();
        app.action("op:jpeg2000:probe_media").unwrap();
        wait_for_operation(&mut app, &mut canvas);
        assert!(
            app.operation.result.contains("State: lossless"),
            "recovery after scoped failure failed: {}",
            app.operation.result
        );
    }

    #[test]
    fn alpha_channel_export_gui_writes_an_alpha_carrying_export_and_formats_details() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("alpha-channel-export-gui");
        let source = data.path.join("alpha-source.mov");
        {
            let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
                &source,
                8,
                4,
                24,
                &crate::media_pipeline::MediaTags::default(),
                &[],
            )
            .unwrap();
            writer.set_brand(crate::media_pipeline::mp4::Mp4Brand::QuickTime);
            writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
            writer.set_video_sample_depth(0x0028);
            for _ in 0..3u32 {
                let mut rgba = Vec::with_capacity(8 * 4 * 4);
                for pixel in 0..32usize {
                    rgba.extend_from_slice(&[
                        24_000u16,
                        12_000,
                        4_000,
                        if pixel % 2 == 0 { 65_535 } else { 32_768 },
                    ]);
                }
                let sample = disc_library::mezzanine_codecs::encode_prores_rgba16(
                    &rgba,
                    8,
                    4,
                    true,
                    disc_library::mezzanine_codecs::ProResProfile::Yuv4444,
                    1,
                    1,
                    1,
                )
                .unwrap();
                writer.write_video_sample(&sample, true).unwrap();
            }
            writer.finish().unwrap();
        }

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:alpha_channel_export").unwrap();
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "op:field:source"),
            "the alpha channel export panel exposes the source field"
        );
        assert!(
            app.hits
                .iter()
                .any(|h| h.action == "op:choice:format:prores_4444"),
            "the alpha channel export panel exposes the format choice"
        );

        let output = data.path.join("gui-alpha-export.mov");
        app.action("op:field:source").unwrap();
        app.input(source.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(output.to_str().unwrap());
        app.action("op:choice:format:prores_4444").unwrap();
        app.action("op:choice:alpha:keep").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            output.is_file(),
            "the GUI alpha channel export must write the movie"
        );
        let response = app
            .operation
            .last_response
            .as_ref()
            .expect("the GUI records the alpha channel export response");
        assert_eq!(response["source_has_alpha"], true);
        assert_eq!(response["alpha_written"], true);
        assert_eq!(response["format"], "prores_4444");
        assert_eq!(response["container"], "mov");

        let (lines, label) =
            operation_result_lines("alpha_channel_export", Some(response), "")
                .expect("the alpha channel export details format");
        assert_eq!(label, "Details");
        assert!(lines[0].contains("8 x 4"), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("Alpha channel written")),
            "{lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("Colour against alpha: keep")),
            "{lines:?}"
        );
        assert!(
            lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "the details must never render raw JSON: {lines:?}"
        );
    }

    #[test]
    fn webp_sequence_gui_writes_the_sequence_and_formats_pictures() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("webp-sequence-gui");
        let source = data.path.join("webp-source.mov");
        {
            let mut writer = crate::media_pipeline::mp4::Mp4Writer::create(
                &source,
                8,
                4,
                24,
                &crate::media_pipeline::MediaTags::default(),
                &[],
            )
            .unwrap();
            writer.set_brand(crate::media_pipeline::mp4::Mp4Brand::QuickTime);
            writer.set_video_codec(*b"ap4h", [0; 4], Vec::new());
            writer.set_video_sample_depth(0x0028);
            for _ in 0..3u32 {
                let mut rgba = Vec::with_capacity(8 * 4 * 4);
                for pixel in 0..32usize {
                    rgba.extend_from_slice(&[
                        24_000u16,
                        12_000,
                        4_000,
                        if pixel % 2 == 0 { 65_535 } else { 32_768 },
                    ]);
                }
                let sample = disc_library::mezzanine_codecs::encode_prores_rgba16(
                    &rgba,
                    8,
                    4,
                    true,
                    disc_library::mezzanine_codecs::ProResProfile::Yuv4444,
                    1,
                    1,
                    1,
                )
                .unwrap();
                writer.write_video_sample(&sample, true).unwrap();
            }
            writer.finish().unwrap();
        }

        let mut app = App::new(start(true));
        let mut canvas = Canvas::new(1200, 750);
        app.action("operations_page").unwrap();
        app.action("op:kind:webp_sequence").unwrap();
        app.draw(&mut canvas);
        assert!(
            app.hits.iter().any(|h| h.action == "op:field:source"),
            "the WebP sequence panel exposes the source field"
        );
        assert!(
            app.hits.iter().any(|h| h.action == "op:field:output"),
            "the WebP sequence panel exposes the output field"
        );
        assert!(
            app.hits
                .iter()
                .any(|h| h.action == "op:choice:mode:lossless"),
            "the WebP sequence panel exposes the encoding choice"
        );

        let output = data.path.join("gui-webp-sequence");
        app.action("op:field:source").unwrap();
        app.input(source.to_str().unwrap());
        app.action("op:field:output").unwrap();
        app.input(output.to_str().unwrap());
        app.action("op:choice:mode:lossless").unwrap();
        app.action("op:choice:alpha:keep").unwrap();
        execute(&mut app, &mut canvas);
        assert!(
            output.join("frame0001.webp").is_file(),
            "the GUI WebP sequence export must write the pictures"
        );
        let response = app
            .operation
            .last_response
            .as_ref()
            .expect("the GUI records the WebP sequence response");
        assert_eq!(response["source_has_alpha"], true);
        assert_eq!(response["alpha_written"], true);
        assert_eq!(response["mode"], "lossless");
        assert_eq!(response["frames"], 3);

        let (lines, label) =
            operation_result_lines("webp_sequence", Some(response), "")
                .expect("the WebP sequence pictures format");
        assert_eq!(label, "Pictures");
        assert!(lines[0].contains("8 x 4"), "{lines:?}");
        assert!(lines[0].contains("3 pictures"), "{lines:?}");
        assert!(
            lines.iter().any(|l| l.contains("Alpha channel written")),
            "{lines:?}"
        );
        assert!(
            lines.iter().all(|l| !l.trim_start().starts_with('{')),
            "the pictures must never render raw JSON: {lines:?}"
        );
        app.action("op:choice:alpha:discard").unwrap();
        execute(&mut app, &mut canvas);
        let response = app.operation.last_response.as_ref().unwrap();
        assert_eq!(response["alpha_written"], false);
        let (lines, _) = operation_result_lines("webp_sequence", Some(response), "").unwrap();
        assert!(lines.iter().any(|line| line.contains("Alpha channel discarded")));
        let bytes = std::fs::read(output.join("frame0002.webp")).unwrap();
        let picture = disc_library::preview_stills::decode_webp_bytes(&bytes, 0).unwrap();
        assert!(!picture.has_alpha);
        assert!(picture.rgba16.chunks_exact(4).all(|px| px[3] == u16::MAX));
    }
}
