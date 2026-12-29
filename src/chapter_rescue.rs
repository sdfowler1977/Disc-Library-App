//! Playback recovery for DVDs that cannot be represented as a flat sector map.
//! Each source stays immutable. A review is never a complete-read receipt.
use super::*;
use serde_json::{json, Value};
use std::io::{Seek, SeekFrom};
fn program_path(log: &str, idx: &Value) -> Option<(usize, usize)> {
    let mut pg = Vec::new();
    let mut set = false;
    let mut title = false;
    for l in log.lines().filter(|s| s.starts_with("dvdnav ")) {
        let num = |tag: &str| l.split_once(tag)?.1.trim().parse::<usize>().ok();
        if let Some(n) = num("- vtsN=") {
            if idx["set"] != n {
                return None;
            }
            set = true
        }
        if let Some(n) = num("- domain=") {
            if n != 2 {
                return None;
            }
            title = true
        }
        if let Some(n) = num("- pgN=") {
            pg.push(n)
        }
    }
    if !set || !title || pg.windows(2).any(|p| p[1] < p[0] || p[1] > p[0] + 1) {
        return None;
    }
    Some((*pg.first()?, *pg.last()?))
}
// MPEG GOP timecodes can have a one-hour offset. Compare against
// the opening and reject resets, backwards jumps and corrupt stamps.
fn gop_ms(s: &[u8], pal: bool) -> Option<u64> {
    let x = u32::from_be_bytes(s.try_into().ok()?);
    let (h, m, t, f) = (
        (x >> 26) & 31,
        (x >> 20) & 63,
        (x >> 13) & 63,
        (x >> 7) & 63,
    );
    let rate = if pal { 25 } else { 30 };
    if x & 0x80000 == 0 || h >= 24 || m >= 60 || t >= 60 || f >= rate {
        return None;
    }
    let minutes = h * 60 + m;
    let mut frames = (minutes * 60 + t) * rate + f;
    if !pal && x >> 31 != 0 {
        frames = frames.checked_sub(2 * (minutes - minutes / 10))?;
    }
    Some(if pal {
        frames as u64 * 40
    } else {
        (frames as u64 * 1001 + 15) / 30
    })
}
fn stamps(p: &Path, pal: bool, tail: bool) -> R<Vec<u64>> {
    let mut f = File::open(p).msg()?;
    const WINDOW: u64 = 10 * 1024 * 1024;
    if tail {
        f.seek(SeekFrom::Start(
            f.metadata().msg()?.len().saturating_sub(WINDOW),
        ))
        .msg()?;
    }
    let mut data = vec![];
    f.take(WINDOW).read_to_end(&mut data).msg()?;
    let mut times = Vec::new();
    for s in data.windows(8) {
        if s[..4] == [0, 0, 1, 184] {
            if let Some(t) = gop_ms(&s[4..], pal) {
                times.push(t);
            }
        }
    }
    let mut good = Vec::new();
    for pair in times.windows(2) {
        if pair[1] > pair[0] && pair[1] - pair[0] <= 1500 {
            good.push(pair[0]);
        }
    }
    Ok(good)
}
fn span(p: &Path, pal: bool) -> R<(u64, u64)> {
    let a = stamps(p, pal, false)?;
    let b = stamps(p, pal, true)?;
    if a.len() < 2 || b.len() < 2 {
        return Err("Insufficient DVD timestamps".into());
    }
    let start = a[0];
    // Split tail timestamps into contiguous forward runs (<= 1.5s step).
    // Retail DVDs commonly append a short (0.5-5s) black exit cell whose VOBID
    // resets the GOP timecode backward; ignore a short trailing exit-cell reset
    // when preceded by the main feature's continuous forward timeline.
    let mut runs: Vec<(usize, u64)> = Vec::new();
    let mut run_len = 1usize;
    let mut run_end = b[0];
    for &t in &b[1..] {
        if t > run_end && t - run_end <= 1500 {
            run_len += 1;
            run_end = t;
        } else {
            runs.push((run_len, run_end));
            run_len = 1;
            run_end = t;
        }
    }
    runs.push((run_len, run_end));
    let mut end = runs.last().unwrap().1;
    if runs.len() >= 2 {
        let (last_len, last_end) = runs[runs.len() - 1];
        let (prev_len, prev_end) = runs[runs.len() - 2];
        if last_len <= 20 && last_end < prev_end && prev_len >= 4 && prev_end > start + 1000 {
            end = prev_end;
        }
    }
    if end <= start + 1000 {
        return Err("Dropped DVD clock".into());
    }
    Ok((start, end))
}
#[derive(Clone)]
struct Part {
    dir: PathBuf,
    start: u64,
    end: u64,
}
fn prefix(dir: &Path, idx: &Value) -> R<(Part, u64)> {
    if !dir.join("read-failure.txt").exists() {
        return Err("No interrupted DVD chapter to resume".into());
    }
    let raw = fs::read_to_string(dir.join("reader.log")).unwrap_or_default();
    let marks = idx["start_ms"].as_array().ok_or("No chapter marks")?;
    let limit = idx["expected_ms"].as_u64().ok_or("Missing runtime")?;
    let has_legacy_nav = raw.lines().any(|s| s.starts_with("dvdnav "));

    if has_legacy_nav {
        let (p, q) = program_path(&raw, idx).ok_or("No continuous DVD program")?;
        if p != 1
            || q == 0
            || q >= marks.len()
            || idx["navigation"] != true
            || (!raw.contains("cannot get next block") && !raw.contains("read failed"))
        {
            return Err("No interrupted DVD chapter to resume".into());
        }
        let (origin, last) = span(&dir.join("feature.mpg"), idx["pal"] == true)?;
        let end = last - origin;
        if end
            < marks[q - 1]
                .as_u64()
                .ok_or("Bad chapter")?
                .saturating_sub(2000)
            || end > marks[q].as_u64().ok_or("Bad chapter")? + 2000
        {
            return Err("DVD clock changed before interruption".into());
        }
        return Ok((
            Part {
                dir: dir.to_owned(),
                start: 0,
                end,
            },
            origin,
        ));
    }

    // Pure-Rust owned DVD reader interrupted mid-disc: validate directly from
    // the MPEG-2 GOP timecodes written to feature.mpg before the read error.
    let feature = dir.join("feature.mpg");
    if !feature.is_file() {
        return Err("No interrupted DVD chapter to resume".into());
    }
    let (origin, last) = span(&feature, idx["pal"] == true)?;
    let end = last.saturating_sub(origin);
    if end < 5000 || end + 3000 >= limit {
        return Err("No interrupted DVD chapter to resume".into());
    }
    Ok((
        Part {
            dir: dir.to_owned(),
            start: 0,
            end,
        },
        origin,
    ))
}
fn next_attempt(marks: &[Value], end: u64, attempt: usize) -> Option<(usize, Option<u64>)> {
    let next = marks.partition_point(|m| m.as_u64().unwrap_or(0) <= end);
    let chapter = marks.get(next)?.as_u64()?;
    let seeks = [3000, 12000, 45000];
    let options: Vec<_> = seeks
        .iter()
        .filter_map(|&v| (end + v + 2000 < chapter).then_some(end + v))
        .collect();
    if attempt < options.len() {
        Some((1, Some(options[attempt])))
    } else {
        let n = next + attempt - options.len();
        marks.get(n)?;
        Some((n + 1, None))
    }
}
fn validated_segment(
    dir: &Path,
    idx: &Value,
    origin: u64,
    end: u64,
    raw: &str,
) -> Option<(u64, u64)> {
    let req = record(&dir.join("start.json")).ok()?;
    let title = idx["title"].as_u64()?;
    let last = idx["chapter_count"].as_u64()?;
    let marks = idx["start_ms"].as_array()?;
    let ch = req["chapter"].as_u64()?;
    let target = req["target"].as_u64()?;
    let limit = idx["expected_ms"].as_u64()?;
    if ch == 0
        || ch > last
        || req["title"] != title
        || req["identity"] != idx["identity"]
        || !raw.contains(&format!(
            "#{title}:{ch}-{title}:{last}' successfully opened"
        ))
    {
        return None;
    }
    let owned_reader_log = raw.starts_with("dvd-reader:");
    let menu = crate::playback::feature_log(raw);
    let raw = menu.unwrap_or(raw);
    let mut programs = Vec::new();
    let mut domain = false;
    let mut matched = false;
    for line in raw.lines().filter(|l| l.starts_with("dvdnav ")) {
        if let Some((_, v)) = line.split_once(" - domain=") {
            if v.trim() != "2" {
                return None;
            }
            domain = true;
        }
        if let Some((_, v)) = line.split_once(" - vtsN=") {
            if v.trim().parse::<u64>().ok()? != idx["set"].as_u64()? {
                return None;
            }
            matched = true;
        }
        if let Some((_, v)) = line.split_once(" - pgN=") {
            programs.push(v.trim().parse::<usize>().ok()?);
        }
    }
    let path = dir.join("feature.mpg");
    let pal = idx["pal"] == true;
    let (start, stop) = if menu.is_some() {
        if programs.last().copied()? < marks.len() {
            return None;
        }
        let start = stamps(&path, pal, false)
            .ok()?
            .first()?
            .checked_sub(origin)?;
        let mut local = idx.clone();
        local["expected_ms"] = json!(limit.checked_sub(start)?);
        let cut = crate::playback::menu_cut(&path, &local).ok()?;
        if cut < 1_000_000 || cut >= file_count(&path) {
            return None;
        }
        save(
            &dir.join("boundary.json"),
            &json!({"bytes":cut,"original":file_count(&path),"start":start,"end":limit})
                .to_string(),
        )
        .ok()?;
        (start, limit)
    } else {
        let (a, b) = span(&path, pal).ok()?;
        (a.checked_sub(origin)?, b.checked_sub(origin)?)
    };
    let limit_tol = (limit / 500).max(3000);
    if start <= end
        || start.abs_diff(target) > 15000
        || stop > limit + limit_tol
        || stop <= start + 1500
    {
        return None;
    }
    // Owned pure-Rust chapter extraction for non-navigation titles has no
    // dvdnav lines; validate purely by chapter open confirmation + GOP clock.
    if owned_reader_log && idx["navigation"] != true {
        return Some((start, stop));
    }
    if !domain || !matched {
        return None;
    }
    let expected = marks.partition_point(|v| v.as_u64().unwrap_or(0) <= start + 1500);
    let ntsc_drift_tol = (start / 400).max(2000);
    let matches_next_ntsc = marks
        .get(expected)
        .and_then(|v| v.as_u64())
        .is_some_and(|m| programs.contains(&(expected + 1)) && start.abs_diff(m) <= ntsc_drift_tol);
    if !programs.is_empty()
        && !programs.contains(&expected)
        && !matches_next_ntsc
        && !(expected > 0
            && programs.contains(&(expected - 1))
            && start.abs_diff(marks[expected - 1].as_u64()?) < ntsc_drift_tol)
    {
        return None;
    }
    Some((start, stop))
}
// DVD navigation may use nominal 30 fps while the feature runs at 30000/1001.
// Use that conversion only when both measured lengths confirm the ratio.
// Every candidate still has to match the feature clock and cross the join.
fn edge_targets(idx: &Value, left: u64, right: u64) -> Vec<u64> {
    if right.saturating_sub(left) < 2000 {
        return vec![];
    }
    let full = idx["expected_ms"].as_u64().unwrap_or(0);
    let menu = idx["menu_length_ms"].as_u64().unwrap_or(0);
    let mut seeks = vec![];
    if idx["pal"] == false
        && full >= 600_000
        && menu < full
        && (u128::from(menu) * 1001).abs_diff(u128::from(full) * 1000) <= 100_000
    {
        let adjusted = (u128::from(left) * 1000 / 1001) as u64;
        for delta in [150, 1250, 2500] {
            let t = adjusted + delta;
            if t < left + 350 && left.saturating_sub(t) < 13_000 {
                seeks.push(t)
            }
        }
    }
    seeks.extend([left + 500, left + (right - left) / 2]);
    seeks
}

/// Human-readable remaining-time estimate shown in damage recovery notifications.
pub(crate) fn format_eta(seconds: u64) -> String {
    if seconds < 60 {
        format!("~{}s left", seconds.max(1))
    } else if seconds < 3600 {
        format!("~{}m left", (seconds + 30) / 60)
    } else {
        let hrs = seconds / 3600;
        let mins = ((seconds % 3600) + 30) / 60;
        if mins >= 60 {
            format!("~{}h left", hrs + 1)
        } else if mins == 0 {
            format!("~{hrs}h left")
        } else {
            format!("~{hrs}h {mins}m left")
        }
    }
}

fn gap_clock(n: u64) -> String {
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        n / 3600000,
        n / 60000 % 60,
        n / 1000 % 60,
        n % 1000
    )
}
#[test]
fn subsecond_gap_remains_visible() {
    assert_eq!(gap_clock(5393522), "01:29:53.522");
    assert_eq!(gap_clock(5393922), "01:29:53.922");
    assert_eq!(format_eta(42), "~42s left");
    assert_eq!(format_eta(840), "~14m left");
    assert_eq!(format_eta(8100), "~2h 15m left");
}
/// Sample MPEG-2 picture coding extensions across up to 4 windows spanning the
/// section (start, 1/3, 2/3, end) and return `(nominal_rate, has_interlaced)`.
fn section_cadence(path: &Path, pal: bool) -> (&'static str, bool) {
    let mut n = 0usize;
    let mut repeats = 0usize;
    let mut interlaced = 0usize;
    if let Ok(mut f) = File::open(path) {
        let len = f.metadata().map(|m| m.len()).unwrap_or(0);
        const WIN: u64 = 4 * 1024 * 1024;
        let offsets: Vec<u64> = if len <= WIN * 4 {
            vec![0]
        } else {
            vec![0, len / 3, (len * 2) / 3, len.saturating_sub(WIN)]
        };
        let chunk_len = if offsets.len() == 1 {
            len.min(16 * 1024 * 1024) as usize
        } else {
            WIN as usize
        };
        let mut buf = vec![0u8; chunk_len];
        for off in offsets {
            if f.seek(SeekFrom::Start(off)).is_err() {
                continue;
            }
            let mut filled = 0usize;
            while filled < buf.len() {
                match f.read(&mut buf[filled..]) {
                    Ok(0) => break,
                    Ok(k) => filled += k,
                    Err(_) => break,
                }
            }
            for w in buf[..filled].windows(9) {
                if w[..4] == [0, 0, 1, 181] && w[4] >> 4 == 8 {
                    n += 1;
                    repeats += ((w[7] >> 1) & 1) as usize;
                    if (w[8] >> 7) & 1 == 0 {
                        interlaced += 1;
                    }
                }
            }
        }
    }
    let has_interlaced = n > 0 && interlaced * 20 >= n;
    let rate = if pal {
        "25/1"
    } else if n > 0 && repeats * 4 <= n {
        "30000/1001"
    } else {
        "24000/1001"
    };
    (rate, has_interlaced)
}
impl Job {
    pub(super) fn continue_movie(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        drive: &Drive,
        idx: &Value,
        source: &Path,
    ) -> R<PathBuf> {
        if crate::playback::reader_audio(idx).is_none() {
            return Err("Please reread the disc with the selected soundtrack".into());
        }
        let (first, origin) = prefix(source, idx)?;
        let base = self
            .local()
            .join(format!("chapter-recovery-{}", idx["audio_id"]));
        fs::create_dir_all(&base).msg()?;
        // Owned Rust VOB/CSS reader replaces external player spawns.
        let title = idx["title"].as_u64().ok_or("Missing title")?;
        let last = idx["chapter_count"]
            .as_u64()
            .ok_or("Missing chapter count")?;
        let marks = idx["start_ms"].as_array().ok_or("Missing chapters")?;
        let limit = idx["expected_ms"].as_u64().ok_or("Missing runtime")?;
        let pal = idx["pal"] == true;
        crate::playback::same_feature(&drive.root, idx, &drive.key)?;
        let mut parts = vec![first];
        // A stopped review can reuse closed, individually validated reads
        // from the same DVD and selected title. Never trust file length alone.
        let mut saved: Vec<_> = fs::read_dir(&base)
            .msg()?
            .flatten()
            .filter(|d| {
                d.file_type().is_ok_and(|k| k.is_dir())
                    && d.file_name().to_string_lossy().starts_with("segment-")
            })
            .filter_map(|d| {
                let dir = d.path();
                let log = fs::read_to_string(dir.join("reader.log")).ok()?;
                if !log.contains("-- logger module stopped --")
                    && crate::playback::feature_log(&log).is_none()
                {
                    return None;
                }
                let (start, end) = validated_segment(&dir, idx, origin, 0, &log)?;
                Some(Part { dir, start, end })
            })
            .collect();
        saved.sort_by_key(|p| (p.start, std::cmp::Reverse(p.end)));
        for p in saved {
            if p.start > parts.last().unwrap().end && p.end > p.start + 1500 {
                parts.push(p);
            }
        }
        let mut failures = 0;
        let mut attempts = 0;
        let max_failures = marks.len().max(12);
        let max_attempts = marks.len().saturating_add(12).max(32);
        let sweep_started = Instant::now();
        let mut dead_probes_done = 0u64;
        while attempts < max_attempts && failures < max_failures {
            self.check()?;
            let end = parts.last().unwrap().end;
            if end + 3000 >= limit {
                break;
            }
            let Some((ch, seek)) = next_attempt(marks, end, failures) else {
                break;
            };
            let target = seek.unwrap_or_else(|| marks[ch - 1].as_u64().unwrap_or(0));
            if !drives().contains(drive) {
                break;
            }
            let remaining_chs = (last as usize).saturating_sub(ch).max(1) as u64;
            let avg_probe_s = if dead_probes_done > 0 {
                (sweep_started.elapsed().as_secs() / dead_probes_done).clamp(45, 240)
            } else {
                120
            };
            let scan_eta = format_eta(remaining_chs.saturating_mul(avg_probe_s));
            self.event(
                tx,
                "Recovering",
                (target as f32 / limit.max(1) as f32).min(0.95),
                &format!(
                    "Damage detected · Repairing DVD · Scanning Ch {ch}/{last} ({scan_eta} max)"
                ),
            );
            let dir = base.join(format!("segment-{}", id()));
            fs::create_dir(&dir).msg()?;
            let path = dir.join("feature.mpg");
            save(&dir.join("start.json"),&json!({"title":title,"chapter":ch,"seek":seek,"target":target,"identity":drive.key}).to_string())?;
            attempts += 1;
            let mut early = false;
            let sectors_total = idx["sectors"].as_u64().unwrap_or(1).max(1);
            let seg_started = Instant::now();
            let _ = crate::playback::dvd_extract_segment(
                &drive.root,
                &dir,
                idx,
                ch as u64,
                last,
                seek,
                None,
                |done, tot| {
                    self.check()?;
                    let mb = (done * 2048) / 1_000_000;
                    let eta_str = if done > 256 && tot > done {
                        let elapsed = seg_started.elapsed().as_secs_f64().max(0.5);
                        let rate = done as f64 / elapsed;
                        let rem = ((tot - done) as f64 / rate.max(1.0)).round() as u64;
                        format!(" · {}", format_eta(rem))
                    } else {
                        String::new()
                    };
                    let note = format!(
                        "Damage detected · Repairing DVD · Ch {ch}/{last} ({:02}:{:02}) · {mb} MB{eta_str}",
                        target / 60000,
                        target / 1000 % 60,
                    );
                    let fraction =
                        target as f32 / limit.max(1) as f32 + done as f32 / sectors_total as f32;
                    self.event(tx, "Recovering", fraction.min(0.99), &note);
                    Ok(())
                },
            );
            if file_count(&path) < 1_000_000 {
                dead_probes_done += 1;
            }
            if file_count(&path) >= 6_000_000 {
                if let Ok(t) = stamps(&path, pal, false) {
                    if let Some(&a) = t.first() {
                        let at = a.saturating_sub(origin);
                        if at <= end || at.abs_diff(target) > 15_000 {
                            early = true;
                        }
                    }
                }
            }
            failures += 1;
            if early || !drives().contains(drive) {
                continue;
            }
            let raw = fs::read_to_string(dir.join("reader.log")).unwrap_or_default();
            let Some((start, stop)) = validated_segment(&dir, idx, origin, end, &raw) else {
                continue;
            };
            parts.push(Part {
                dir,
                start,
                end: stop,
            });
            failures = 0;
            crate::reliability::step(self, "chapter_resumed", "");
            if stop + 3000 >= limit {
                break;
            }
        }
        if parts.len() < 2 {
            return Err("No verified later chapters".into());
        }
        // A time seek can round several seconds past the error. Try
        // earlier landing points with bounded reads before making a join.
        for i in 1..parts.len().min(9) {
            let left = parts[i - 1].end;
            let right = parts[i].start;
            let gap = right.saturating_sub(left);
            if gap < 2000 || gap > 90_000 {
                continue;
            }

            for target in edge_targets(idx, left, right) {
                self.check()?;
                if !drives().contains(drive) {
                    break;
                }
                if target >= right {
                    break;
                }
                if let Some((a, b)) = fs::read_dir(&base).msg()?.flatten().find_map(|e| {
                    if !e.file_name().to_string_lossy().starts_with("edge-")
                        || !e.file_type().ok()?.is_dir()
                    {
                        return None;
                    }
                    let dir = e.path();
                    if record(&dir.join("start.json")).ok()?["target"] != target
                        || record(&dir.join("usable.json")).ok()?["end"] != right
                    {
                        return None;
                    }
                    validated_segment(
                        &dir,
                        idx,
                        origin,
                        left,
                        &fs::read_to_string(dir.join("reader.log")).ok()?,
                    )
                }) {
                    if a + 1000 < right && b >= right + 1000 {
                        break;
                    }
                }
                let d = base.join(format!("edge-{}", id()));
                fs::create_dir(&d).msg()?;
                let req = json!({"title":title,"identity":drive.key,"chapter":1,"target":target,"edge":true});
                save(&d.join("start.json"), &req.to_string())?;
                self.event(
                    tx,
                    "Recovering",
                    0.,
                    &format!(
                        "Checking gap {i} near {:02}:{:02}",
                        left / 60000,
                        left / 1000 % 60
                    ),
                );
                let _ = crate::playback::dvd_extract_segment(
                    &drive.root,
                    &d,
                    idx,
                    1,
                    last,
                    Some(target),
                    Some(18_000),
                    |_done, _tot| self.check(),
                );
                if !drives().contains(drive) {
                    break;
                }
                let raw = fs::read_to_string(d.join("reader.log")).unwrap_or_default();
                let Some((a, b)) = validated_segment(&d, idx, origin, left, &raw) else {
                    continue;
                };
                if a + 1000 < right && b >= right + 1000 {
                    // Use only the non-overlapping prefix of this extra read.
                    save(
                        &d.join("usable.json"),
                        &json!({"start":a,"end":right,"before":i}).to_string(),
                    )?;
                    crate::reliability::step(self, "gap_reduced", "");
                    break;
                }
            }
        }
        let mut joined = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            if i > 0 {
                let best = fs::read_dir(&base)
                    .msg()?
                    .flatten()
                    .filter_map(|e| {
                        if !e.file_name().to_string_lossy().starts_with("edge-")
                            || !e.file_type().ok()?.is_dir()
                        {
                            return None;
                        }
                        let dir = e.path();
                        let receipt = record(&dir.join("usable.json")).ok()?;
                        if receipt["end"] != p.start {
                            return None;
                        }
                        let raw = fs::read_to_string(dir.join("reader.log")).ok()?;
                        let (a, b) = validated_segment(&dir, idx, origin, parts[i - 1].end, &raw)?;
                        (a + 1000 < p.start && b >= p.start + 1000).then_some(Part {
                            dir,
                            start: a,
                            end: p.start,
                        })
                    })
                    .min_by_key(|p| p.start);
                if let Some(edge) = best {
                    joined.push(edge)
                }
            }
            joined.push(p.clone());
        }
        // A retry that found no extra footage should keep the verified movie.
        let root = self.recovery_folder();
        if let (Some(path), Ok(old)) = (
            self.recovery_preview_path(),
            record(&root.join("Chapter gaps.json")),
        ) {
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .rsplitn(3, '-')
                .take(2)
                .collect::<Vec<_>>();
            if id.len() == 2
                && id
                    .iter()
                    .all(|s| !s.is_empty() && s.bytes().all(|n| n.is_ascii_digit()))
            {
                let decode = self
                    .local()
                    .join(format!("review-{}-{}", id[1], id[0]))
                    .join("decode.txt");
                let same = old["segments"].as_array().is_some_and(|segs| {
                    segs.len() == joined.len()
                        && segs.iter().zip(&joined).all(|(a, p)| {
                            a["from_ms"] == p.start
                                && a["to_ms"] == p.end
                                && a["source_bytes"] == file_count(&p.dir.join("feature.mpg"))
                        })
                });
                let expected_cached_ms = old["total_ms"]
                    .as_u64()
                    .unwrap_or_else(|| joined.iter().map(|p| p.end - p.start).sum());
                if same
                    && old["ai_gap_repair"] == true
                    && fs::read_to_string(decode)
                        .is_ok_and(|s| s.trim_end().ends_with("progress=end"))
                    && crate::media_pipeline::source::probe(&path)
                        .is_ok_and(|v| (v.ticks / 10000).abs_diff(expected_cached_ms) <= 2500)
                {
                    let title = self.title();
                    let _ = crate::media_pipeline::mp4::set_mp4_title(&path, &title);
                    if !clean(&title).is_empty() {
                        self.name = clean(&title);
                    }
                    if self
                        .deliver(tx, cfg, &path, "Repaired DVD  ·  Saved to library")
                        .is_ok()
                    {
                        let _ = fs::remove_file(&path);
                        let _ = fs::remove_file(root.join("latest.txt"));
                        return Ok(self.saved.clone());
                    }
                    return Ok(path);
                }
            }
        }
        self.render_parts(tx, cfg, idx, &joined, limit)
    }
    /// Run one step of the review, reporting how far it has come.
    ///
    /// The step is done in this process, so the progress comes from the work
    /// itself rather than from the log of an outside program.
    fn run_review(
        &mut self,
        tx: &Sender<Job>,
        desc: &str,
        start: f32,
        weight: f32,
        work: impl FnOnce(&mut dyn FnMut(f32) -> R<()>) -> R<()>,
    ) -> R<()> {
        let mut report = |fraction: f32| -> R<()> {
            self.check()?;
            self.event(tx, "Recovering", start + weight * fraction, desc);
            Ok(())
        };
        work(&mut report)
    }
    fn render_parts(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        idx: &Value,
        parts: &[Part],
        limit: u64,
    ) -> R<PathBuf> {
        let root = self.recovery_folder();
        fs::create_dir_all(&root).msg()?;
        let stamp = id();
        let work = self.local().join(format!("review-{stamp}"));
        fs::create_dir(&work).msg()?;
        let mut spans = Vec::new();
        let mut pos = 0u64;
        let mut source_total = 0u64;
        let mut gaps = Vec::new();
        let mut report = String::from(
            "Damaged DVD recovery with AI missing-frame repair\n\nShort unreadable disc gaps (up to 8 seconds) between verified sections are automatically reconstructed in pure Rust using bidirectional optical-flow motion interpolation (or motion-damped cross-dissolve across hard scene cuts) to preserve runtime and A/V sync. Longer gaps remain logged below for optional owned donor-disc repair.\n",
        );
        let movie_title = self.title();
        let chapter_for = |ms: u64| -> usize {
            idx["start_ms"]
                .as_array()
                .map(|m| m.partition_point(|v| v.as_u64().unwrap_or(0) <= ms))
                .unwrap_or(0)
        };
        let add_gap = |a: u64,
                       b: u64,
                       at: u64,
                       bridge: Option<&crate::frame_repair::GapBridgeReport>,
                       report: &mut String,
                       gaps: &mut Vec<Value>| {
            if b > a {
                let chapter = chapter_for(a);
                let missing_ms = b - a;
                if let Some(br) = bridge {
                    report.push_str(&format!(
                        "\nChapter {} had a {}.{:03}-second unreadable scratch ({} to {} on the DVD), repaired at {} using {} ({} AI-synthesized frames, {}.{:03}s).\n",
                        chapter,
                        missing_ms / 1000,
                        missing_ms % 1000,
                        gap_clock(a),
                        gap_clock(b),
                        gap_clock(at),
                        br.kind.human_label(),
                        br.frames_synthesized,
                        br.duration_ms / 1000,
                        br.duration_ms % 1000,
                    ));
                    gaps.push(json!({
                        "from_ms": a,
                        "to_ms": b,
                        "approximate_seconds": a / 1000,
                        "approximate_chapter": chapter,
                        "review_ms": at,
                        "ai_reconstructed": true,
                        "reconstructed_frames": br.frames_synthesized,
                        "reconstructed_ms": br.duration_ms,
                        "reconstruction_mode": br.kind.label(),
                        "bidirectional_mad": br.mean_bidirectional_mad,
                        "search_query": format!("{movie_title} official movie clip scene DVD chapter {chapter}")
                    }));
                } else {
                    report.push_str(&format!(
                        "\nChapter {} is missing about {}.{:03} seconds, from {} to {} on the DVD. Review the join around {} in this copy.\n",
                        chapter,
                        missing_ms / 1000,
                        missing_ms % 1000,
                        gap_clock(a),
                        gap_clock(b),
                        gap_clock(at)
                    ));
                    gaps.push(json!({
                        "from_ms": a,
                        "to_ms": b,
                        "approximate_seconds": a / 1000,
                        "approximate_chapter": chapter,
                        "review_ms": at,
                        "ai_reconstructed": false,
                        "search_query": format!("{movie_title} official movie clip scene DVD chapter {chapter}")
                    }));
                }
            }
        };
        let audio = crate::playback::reader_audio(idx).ok_or("Missing audio")? & 255;
        let limit_tol = (limit / 500).max(3000);
        for p in parts.iter() {
            if p.start < pos || p.end <= p.start || p.end > limit + limit_tol {
                return Err("Overlapping DVD clocks".into());
            }
            source_total += p.end - p.start;
            pos = p.end;
        }
        let wide = idx["wide"] == true;
        let pal = idx["pal"] == true;
        let native_h = if pal { 576u32 } else { 480u32 };
        let h = if cfg.height > 0 {
            cfg.height.clamp(native_h, 2160) & !1
        } else {
            native_h
        };
        let w = if wide {
            (((u64::from(h) * 16 + 4) / 9) as u32) & !1
        } else {
            (((u64::from(h) * 4 + 1) / 3) as u32) & !1
        };
        let (bridge_rate, _) = section_cadence(&parts[0].dir.join("feature.mpg"), pal);
        let (rate_n, rate_d) = bridge_rate
            .split_once('/')
            .and_then(|(n, d)| Some((n.parse::<u32>().ok()?, d.parse::<u32>().ok()?)))
            .unwrap_or((25, 1));
        let q = cfg.quality;
        let part_bitrate_kbps = q.kbps(h, true);

        // Honour configured AI restoration tier (Fast SOTA, Smart Temporal
        // Neural VSR, or Deep AI) so recovered films keep full HD/AI quality
        // instead of dropping back to blurry 480p Spline.
        let extra = crate::overrides::load_extra_settings();
        let upscale_mode_cfg = crate::overrides::resolve_upscale_mode(&extra).value;
        let hw_workers = if h > native_h
            && !upscale_mode_cfg.eq_ignore_ascii_case("fast")
            && !upscale_mode_cfg.eq_ignore_ascii_case("fast_sota")
        {
            crate::sr_engine::ModelBackend::parallel_workers()
        } else {
            Vec::new()
        };
        let resolved_tier =
            crate::temporal_vsr::resolve_effective_mode(&upscale_mode_cfg, &hw_workers);
        let ai_backend = crate::overrides::resolve_upscale_ai_backend(&extra).value;
        let ai_denoise = crate::overrides::resolve_upscale_denoise(&extra).value;
        let ai_sharpen = crate::overrides::resolve_upscale_sharpen(&extra).value;
        let weights_opt = if h <= native_h
            || resolved_tier == crate::temporal_vsr::ResolvedUpscaleMode::Fast
        {
            None
        } else if let Some(custom) = crate::temporal_vsr::ProTuning::load_active().weights_path {
            Some(custom)
        } else {
            crate::planner::dvd_model_weights().ok()
        };
        let parallel_pool = weights_opt.as_deref().and_then(|wp| {
            crate::upscale_rust::ParallelNeuralPool::try_open_with_mode(
                &ai_backend,
                Some(wp),
                ai_denoise,
                ai_sharpen,
                &upscale_mode_cfg,
            )
            .ok()
            .flatten()
        });
        let use_detail_recon = parallel_pool.is_none() && h > native_h && !q.grain();

        let mut elapsed = 0u64;
        let mut reused_ms = 0u64;
        let mut render_started = Instant::now();
        let parts_cache_dir = self.local().join("rendered-parts");
        let _ = fs::create_dir_all(&parts_cache_dir);
        let tier_tag = match resolved_tier {
            crate::temporal_vsr::ResolvedUpscaleMode::Fast => "fast",
            crate::temporal_vsr::ResolvedUpscaleMode::TemporalAi => "temporal",
            crate::temporal_vsr::ResolvedUpscaleMode::DeepAi => "deep",
        };
        let mut written: Vec<std::path::PathBuf> = Vec::new();
        let mut written_ms: Vec<u64> = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            let mut input = p.dir.join("feature.mpg");
            if let Ok(receipt) = record(&p.dir.join("boundary.json")) {
                let bytes = receipt["bytes"].as_u64().ok_or("Invalid menu boundary")?;
                if bytes == 0
                    || receipt["original"] != file_count(&input)
                    || receipt["start"] != p.start
                    || receipt["end"] != p.end
                {
                    return Err("Changed DVD ending".into());
                }
                let short = work.join(format!("feature{i}.mpg"));
                let mut reader = File::open(&input).msg()?.take(bytes);
                let mut out = File::create_new(&short).msg()?;
                if std::io::copy(&mut reader, &mut out).msg()? != bytes {
                    return Err("Incomplete DVD ending".into());
                }
                drop(out);
                input = short;
            }
            let duration = p.end - p.start;
            // Allow 0.33% (>= 4s) tolerance for NTSC 1001/1000 GOP drift and short exit cells.
            let tol = (duration / 300).max(4000);
            let src_len = file_count(&input);
            let cached_part = parts_cache_dir.join(format!(
                "part-{i}-{src_len}-{w}x{h}-{part_bitrate_kbps}-{tier_tag}.mp4"
            ));
            if cached_part.is_file() {
                if let Ok(info) = crate::media_pipeline::source::probe(&cached_part) {
                    let actual_ms = info.ticks / 10000;
                    if actual_ms > 0 && actual_ms.abs_diff(duration) <= tol {
                        self.event(
                            tx,
                            "Recovering",
                            (0.76 * (elapsed + duration) as f32 / source_total.max(1) as f32)
                                .clamp(0.0, 0.76),
                            &format!(
                                "Reusing verified rendered section {}/{} ({h}p)",
                                i + 1,
                                parts.len()
                            ),
                        );
                        written.push(cached_part);
                        written_ms.push(actual_ms);
                        elapsed += duration;
                        reused_ms += duration;
                        render_started = Instant::now();
                        continue;
                    }
                }
                let _ = fs::remove_file(&cached_part);
            }
            let (part_rate, part_interlaced) = section_cadence(&input, pal);
            let (part_rate_n, part_rate_d) = part_rate
                .split_once('/')
                .and_then(|(n, d)| Some((n.parse::<u32>().ok()?, d.parse::<u32>().ok()?)))
                .unwrap_or((25, 1));
            let output = work.join(format!("part{i}.mp4"));
            let base_frac = 0.76 * elapsed as f32 / source_total.max(1) as f32;
            let weight = 0.76 * duration as f32 / source_total.max(1) as f32;
            let remaining_work_ms = source_total.saturating_sub(reused_ms).max(1);
            let work_base_ms = elapsed.saturating_sub(reused_ms);
            let mut render_report = |fraction: f32| -> R<()> {
                self.check()?;
                let overall = (base_frac + weight * fraction).clamp(0.0, 0.76);
                let active_frac = ((work_base_ms as f64 + duration as f64 * fraction as f64)
                    / remaining_work_ms as f64)
                    .clamp(0.0, 1.0);
                let eta_tag = if active_frac >= 0.01 {
                    let secs = render_started.elapsed().as_secs_f64();
                    let rem = ((secs / active_frac) * (1.0 - active_frac)).round() as u64;
                    format!(" · {}", format_eta(rem))
                } else {
                    " · estimating time".into()
                };
                let desc = format!(
                    "Repairing damaged DVD ({h}p) · section {}/{}{eta_tag}",
                    i + 1,
                    parts.len(),
                );
                self.event(tx, "Recovering", overall, &desc);
                Ok(())
            };
            let mut request = crate::media_pipeline::EncodeRequest {
                source: &input,
                output: &output,
                height: h,
                bitrate_kbps: part_bitrate_kbps,
                tags: crate::media_pipeline::MediaTags::default(),
                chapters: Vec::new(),
                cleanup: Default::default(),
                deinterlace: if part_interlaced || part_rate != "24000/1001" {
                    Some(crate::media_pipeline::deinterlace::Parity::Auto)
                } else {
                    None
                },
                resampler: crate::media_pipeline::scale::Resampler::Lanczos,
                frame_rate: Some((part_rate_n, part_rate_d)),
                target: Some((w, h)),
                detail: use_detail_recon,
                grain: None,
                audio_stream: Some(audio as u8),
                audio_out: None,
                pad: None,
                neural: None,
                reframe: None,
                progress: &mut render_report,
            };
            match parallel_pool.as_ref() {
                Some(pool) => {
                    crate::media_pipeline::encode_with_neural_pool(&mut request, pool).map(|_| ())
                }
                None => crate::media_pipeline::encode(&mut request).map(|_| ()),
            }?;
            self.check()?;
            let info = crate::media_pipeline::source::probe(&output)?;
            let actual_ms = info.ticks / 10000;
            if actual_ms.abs_diff(duration) > tol {
                return Err(format!(
                    "Review section length changed ({actual_ms} ms vs {duration} ms)"
                ));
            }
            // Persist the verified rendered section so resuming after any later
            // interruption never repeats hours of AI upscaling!
            let final_part = if fs::rename(&output, &cached_part).is_ok() {
                cached_part
            } else {
                output
            };
            written.push(final_part);
            written_ms.push(actual_ms);
            elapsed += duration;
        }

        // Synthesize pure-Rust AI missing-frame bridges across short damaged
        // gaps (80 ms ..= 8000 ms, e.g. a 2.7-second scratch) between verified
        // sections so playback stays smooth and runtime/sync are preserved.
        let mut concat_paths: Vec<std::path::PathBuf> = Vec::new();
        let mut bridge_files: Vec<std::path::PathBuf> = Vec::new();
        let mut bridged_before: Vec<Option<u64>> = vec![None; parts.len()];
        let mut total = 0u64;
        let mut repaired_gaps = 0usize;
        let mut prev_end = 0u64;
        for (i, p) in parts.iter().enumerate() {
            if i == 0 {
                if p.start > 0 {
                    add_gap(0, p.start, 0, None, &mut report, &mut gaps);
                }
            } else {
                let gap_ms = p.start.saturating_sub(prev_end);
                let mut bridge_rep: Option<crate::frame_repair::GapBridgeReport> = None;
                if gap_ms >= crate::frame_repair::MIN_AI_GAP_MS
                    && gap_ms <= crate::frame_repair::MAX_AI_GAP_MS
                {
                    let bridge_path = work.join(format!("bridge{i}.mp4"));
                    let desc = format!(
                        "AI reconstructing {}.{:01}s missing block (gap {i})",
                        gap_ms / 1000,
                        (gap_ms % 1000) / 100
                    );
                    let prev_path = &written[i - 1];
                    let next_path = &written[i];
                    let mut rendered: Option<crate::frame_repair::GapBridgeReport> = None;
                    let res = self.run_review(
                        tx,
                        &desc,
                        0.76 + 0.04 * (i as f32 / parts.len().max(1) as f32),
                        0.04 / parts.len().max(1) as f32,
                        |_report| {
                            let rep = crate::frame_repair::render_ai_gap_bridge(
                                prev_path,
                                next_path,
                                &bridge_path,
                                gap_ms,
                                (rate_n, rate_d),
                                part_bitrate_kbps,
                            )?;
                            rendered = Some(rep);
                            Ok(())
                        },
                    );
                    match res {
                        Ok(()) => {
                            if let Some(rep) = rendered {
                                add_gap(
                                    prev_end,
                                    p.start,
                                    total,
                                    Some(&rep),
                                    &mut report,
                                    &mut gaps,
                                );
                                total += rep.duration_ms;
                                bridged_before[i] = Some(rep.duration_ms);
                                concat_paths.push(bridge_path.clone());
                                bridge_files.push(bridge_path);
                                repaired_gaps += 1;
                                bridge_rep = Some(rep);
                            }
                        }
                        Err(e) => {
                            let _ = fs::remove_file(&bridge_path);
                            crate::reliability::step(self, "ai_gap_bridge_skipped", &e);
                        }
                    }
                }
                if bridge_rep.is_none() && p.start > prev_end {
                    add_gap(prev_end, p.start, total, None, &mut report, &mut gaps);
                }
            }
            spans.push(json!({
                "from_ms": p.start,
                "to_ms": p.end,
                "review_ms": total,
                "source_bytes": file_count(&p.dir.join("feature.mpg"))
            }));
            concat_paths.push(written[i].clone());
            total += written_ms.get(i).copied().unwrap_or(p.end - p.start);
            prev_end = p.end;
        }
        if prev_end + 3000 < limit {
            add_gap(prev_end, limit, total, None, &mut report, &mut gaps);
        }

        // Preserve selectable alternate DVD audio tracks (e.g. Spanish 2.0,
        // English commentary) across every recovered section, matching any
        // AI gap bridge with silent AC-3 frames so all soundtracks stay in sync.
        let primary_lang = idx["language"]
            .as_str()
            .and_then(crate::dvd_subtitles::normalize_iso639_2)
            .unwrap_or(*b"und");
        let mut alt_audio_files: Vec<(PathBuf, [u8; 3], String)> = Vec::new();
        if idx["multi_audio"] == true {
            for (stream_id, lang, label) in crate::playback::alternate_tracks(idx) {
                let mut combined = Vec::<u8>::new();
                let mut template_frame: Option<Vec<u8>> = None;
                for (i, p) in parts.iter().enumerate() {
                    if let Some(gap_ms) = bridged_before[i] {
                        if let Some(ref tmpl) = template_frame {
                            if let Some(silent) =
                                crate::media_pipeline::ac3::build_silent_frame_like(tmpl)
                            {
                                let n_frames = ((gap_ms + 16) / 32).max(1) as usize;
                                for _ in 0..n_frames {
                                    combined.extend_from_slice(&silent);
                                }
                            }
                        }
                    }
                    let mpg = p.dir.join("feature.mpg");
                    if let Ok(bytes) =
                        crate::media_pipeline::ps::extract_audio_stream(&mpg, stream_id as u8)
                    {
                        if !bytes.is_empty() {
                            if template_frame.is_none() {
                                let split = crate::media_pipeline::ac3::split_syncframes(&bytes);
                                template_frame = split.frames.first().cloned();
                            }
                            combined.extend_from_slice(&bytes);
                        }
                    }
                }
                if !combined.is_empty() {
                    let alt_path = work.join(format!("alt-audio-{stream_id:x}.ac3"));
                    if fs::write(&alt_path, &combined).is_ok() {
                        let code =
                            crate::dvd_subtitles::normalize_iso639_2(lang).unwrap_or(*b"und");
                        alt_audio_files.push((alt_path, code, label));
                    }
                }
            }
        }

        // Merge selectable DVD VobSub subtitle tracks across every recovered
        // section, offsetting each part's cue timestamps onto the restored
        // review timeline (accounting for any AI-reconstructed gap bridges).
        let merged_subtitles: Vec<crate::media_pipeline::mux::SubtitleTrack> =
            if let Some(catalog) = crate::dvd_subtitles::load_catalog_from_selection(idx) {
                let prefs = crate::playback::preferred_languages();
                let primary_lang = idx["language"]
                    .as_str()
                    .and_then(crate::dvd_subtitles::normalize_iso639_2)
                    .unwrap_or(*b"und");
                let mut by_sub: std::collections::BTreeMap<
                    u8,
                    crate::media_pipeline::mux::SubtitleTrack,
                > = std::collections::BTreeMap::new();
                for (i, p) in parts.iter().enumerate() {
                    let review_offset = spans
                        .get(i)
                        .and_then(|s| s["review_ms"].as_u64())
                        .unwrap_or(0);
                    let mpg = p.dir.join("feature.mpg");
                    if let Ok(tracks) = crate::dvd_subtitles::extract_subtitles_from_mpg(
                        &mpg,
                        &catalog,
                        &prefs,
                        primary_lang,
                    ) {
                        for tr in tracks {
                            let entry = by_sub.entry(tr.substream_id).or_insert_with(|| {
                                crate::media_pipeline::mux::SubtitleTrack {
                                    name: tr.name,
                                    language: tr.language,
                                    width: tr.width,
                                    height: tr.height,
                                    palette_yuv: tr.palette_yuv,
                                    enabled: tr.default_enabled,
                                    samples: Vec::new(),
                                }
                            });
                            for cue in tr.samples {
                                entry
                                    .samples
                                    .push(crate::media_pipeline::mux::SubtitleSample {
                                        pts_ms: review_offset.saturating_add(cue.pts_ms),
                                        duration_ms: cue.duration_ms,
                                        data: cue.data,
                                    });
                            }
                        }
                    }
                }
                let pref_codes: Vec<[u8; 3]> = prefs
                    .iter()
                    .filter_map(|s| crate::dvd_subtitles::normalize_iso639_2(s))
                    .collect();
                let mut out: Vec<_> = by_sub.into_values().collect();
                for t in &mut out {
                    t.samples.sort_by_key(|s| s.pts_ms);
                    for j in 0..t.samples.len().saturating_sub(1) {
                        let gap = t.samples[j + 1].pts_ms.saturating_sub(t.samples[j].pts_ms);
                        if gap > 0 && t.samples[j].duration_ms > gap {
                            t.samples[j].duration_ms = gap;
                        }
                    }
                }
                out.sort_by_key(|t| {
                    let rank = pref_codes
                        .iter()
                        .position(|&c| c == t.language)
                        .unwrap_or(pref_codes.len() + 1);
                    (rank, t.name.contains("Commentary"))
                });
                out
            } else {
                Vec::new()
            };

        let temp = root.join(format!("{stamp}.part.mp4"));
        let concat_refs: Vec<&Path> = concat_paths.iter().map(|p| p.as_path()).collect();
        let extra_audio_tracks: Vec<crate::media_pipeline::mux::AudioTrack<'_>> = alt_audio_files
            .iter()
            .map(
                |(path, lang, label)| crate::media_pipeline::mux::AudioTrack {
                    name: label.as_str(),
                    language: *lang,
                    path: path.as_path(),
                },
            )
            .collect();
        self.run_review(
            tx,
            if repaired_gaps > 0 {
                "Assembling chapters and AI-repaired sections"
            } else {
                "Assembling playable chapters"
            },
            0.80,
            0.04,
            |_report| {
                let mut tags = crate::media_pipeline::MediaTags::default();
                // Always stamp the clean original movie title into the MP4 container
                // metadata (never "INCOMPLETE DVD RECOVERY"), keeping physical gap
                // notes cleanly in Chapter gaps.json / Recovery.txt.
                tags.title = movie_title.clone();
                crate::media_pipeline::mux::concat_with_tracks(
                    &concat_refs,
                    "Original Dolby Digital",
                    primary_lang,
                    &extra_audio_tracks,
                    &merged_subtitles,
                    &temp,
                    &tags,
                )
                .map(|_| ())
            },
        )?;
        self.run_review(
            tx,
            "Checking repaired picture and sound",
            0.84,
            0.16,
            |_report| crate::media_pipeline::video_track::count_decoded_frames(&temp).map(|_| ()),
        )?;
        let info = crate::media_pipeline::source::probe(&temp)?;
        if (info.ticks / 10000).abs_diff(total) > 2500
            || info.video != crate::media_pipeline::source::VIDEO_H264
            || (info.audio != crate::media_pipeline::source::AUDIO_AAC
                && info.audio != crate::media_pipeline::source::AUDIO_AC3)
        {
            return Err(format!(
                "Chapter review did not verify (ticks={}ms vs {total}ms, video=0x{:08x}, audio=0x{:08x})",
                info.ticks / 10000,
                info.video,
                info.audio
            ));
        }
        self.check()?;
        save(&root.join(format!("{stamp}-Recovery.txt")), &report)?;
        save(
            &root.join("Chapter gaps.json"),
            &serde_json::to_string_pretty(&json!({
                "gaps": gaps,
                "segments": spans,
                "incomplete": !gaps.is_empty(),
                "ai_gap_repair": true,
                "repaired_gaps": repaired_gaps,
                "total_ms": total
            }))
            .map_err(|e| e.to_string())?,
        )?;
        save(&root.join("Recovery.txt"), &report)?;
        if self.look_for_scenes(tx, &root).is_err() {
            self.check()?;
        }

        // Ensure the job's library filename uses the clean original movie title
        // before delivering the completed repaired movie into the configured library.
        let clean_movie_name = clean(&movie_title);
        if !clean_movie_name.is_empty() {
            self.name = clean_movie_name.clone();
        }
        let delivery_msg = if repaired_gaps > 0 && gaps.is_empty() {
            format!(
                "{} × {}  ·  AI-repaired ({repaired_gaps} gap{})  ·  Saved to library",
                info.size.0,
                info.size.1,
                if repaired_gaps == 1 { "" } else { "s" }
            )
        } else if repaired_gaps > 0 {
            format!(
                "{} × {}  ·  Repaired ({repaired_gaps} AI gap{}, see Recovery.txt)  ·  Saved to library",
                info.size.0,
                info.size.1,
                if repaired_gaps == 1 { "" } else { "s" }
            )
        } else {
            format!(
                "{} × {}  ·  Recovered playable chapters (see Recovery.txt)  ·  Saved to library",
                info.size.0, info.size.1
            )
        };

        // Clean up intermediate per-part render artifacts before library transfer.
        for i in 0..written.len() {
            let _ = fs::remove_file(work.join(format!("part{i}.mp4")));
            let _ = fs::remove_file(work.join(format!("feature{i}.mpg")));
        }
        for bf in &bridge_files {
            let _ = fs::remove_file(bf);
        }
        for (af, _, _) in &alt_audio_files {
            let _ = fs::remove_file(af);
        }

        // Deliver the completed repaired movie straight into the Movies library
        // under the clean original title. If the library folder is temporarily
        // offline/unreachable, keep the clean-titled movie safely in the recovery
        // folder so no render work is ever lost.
        match self.deliver(tx, cfg, &temp, &delivery_msg) {
            Ok(()) => {
                let _ = fs::remove_file(&temp);
                let _ = fs::remove_file(root.join("latest.txt"));
                // Remove any older Incomplete-*.mp4 preview files for this job so
                // the user isn't left with stale multi-GB duplicates in Videos.
                if let Ok(entries) = fs::read_dir(&root) {
                    for entry in entries.flatten() {
                        let fname = entry.file_name();
                        let fname = fname.to_string_lossy();
                        if fname.starts_with("Incomplete-") && fname.ends_with(".mp4") {
                            let _ = fs::remove_file(entry.path());
                        }
                    }
                }
                crate::reliability::step(
                    self,
                    if repaired_gaps > 0 {
                        "chapter_review_ai_repaired_delivered"
                    } else {
                        "chapter_review_delivered"
                    },
                    "",
                );
                Ok(self.saved.clone())
            }
            Err(deliver_err) => {
                let fallback_name = format!("{}.mp4", clean(&self.title()));
                let out = root.join(&fallback_name);
                publish(&temp, &out)?;
                save(&root.join("latest.txt"), &fallback_name)?;
                crate::reliability::step(self, "chapter_review_delivery_deferred", &deliver_err);
                Err(format!(
                    "Repaired movie saved to {} (could not move to library folder: {deliver_err})",
                    out.display()
                ))
            }
        }
    }
}
pub fn resume_chapters(id: &str) -> R<String> {
    let mut job = history()
        .into_iter()
        .find(|j| j.id == id && matches!(j.phase.as_str(), "Attention" | "Stopped"))
        .ok_or("Choose a stopped job")?;
    let _owner = job.own_job()?;
    if saved_job(&job.local()).is_some() {
        return Err("Already saved".into());
    }
    let drive = job.drive.clone().ok_or("Missing DVD")?;
    if !drives().contains(&drive) {
        return Err("Insert the original DVD".into());
    }
    let (dir, idx) = latest_rescue(&job.local(), &drive).ok_or("No matching failed read")?;
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    let printer = std::thread::spawn(move || {
        let mut last = String::new();
        for ev in rx {
            let line = format!("{} {:.0}% {}", ev.phase, ev.pct * 100., ev.note);
            if line != last {
                eprintln!("{line}");
                last = line;
            }
        }
    });
    let cfg = Config::load();
    job.trigger = "retry";
    job.event(&tx, "Recovering", 0., "Recovering accessible chapters");
    job.persist()?;
    crate::reliability::begin(&mut job, &cfg, true);
    let result = job.continue_movie(&tx, &cfg, &drive, &idx, &dir);
    if job.phase != "Saved" {
        let note = match &result {
            Ok(_) => "Repaired movie saved to library. Safe to eject.",
            Err(e) => e.as_str(),
        };
        job.event(
            &tx,
            if job.check().is_err() {
                "Stopped"
            } else {
                "Attention"
            },
            0.,
            note,
        );
    }
    drop(tx);
    let _ = printer.join();
    job.persist()?;
    crate::reliability::finish(&job);
    result.map(|p| p.display().to_string())
}
#[test]
fn seek_correction_requires_measured_ntsc_difference() {
    let mut idx = json!({"expected_ms":7478271,"menu_length_ms":7470800,"pal":false});
    let got = edge_targets(&idx, 5393522, 5402264);
    assert_eq!(got[0], 5388283);
    assert!(got.windows(2).all(|w| w[0] < w[1]));
    idx["pal"] = json!(true);
    assert_eq!(edge_targets(&idx, 5393522, 5402264), vec![5394022, 5397893]);
    idx["pal"] = json!(false);
    idx["menu_length_ms"] = json!(7478271);
    assert_eq!(edge_targets(&idx, 5393522, 5402264).len(), 2);
    assert!(edge_targets(&idx, 900, 1200).is_empty());
}
#[test]
fn chapter_positions_and_backtracks() {
    let idx = json!({"set":2});
    let log="dvdnav debug: - vtsN=2\ndvdnav debug: - domain=2\ndvdnav debug: - pgN=1\ndvdnav debug: - pgN=2\n";
    assert_eq!(program_path(log, &idx), Some((1, 2)));
    assert_eq!(
        program_path(&format!("{log}dvdnav debug: - pgN=1"), &idx),
        None
    );
    let marks = vec![json!(0), json!(60000), json!(100000)];
    assert_eq!(next_attempt(&marks, 15000, 0), Some((1, Some(18000))));
    assert_eq!(next_attempt(&marks, 59000, 0), Some((2, None)));
    assert_eq!(next_attempt(&marks, 69000, 2), Some((3, None)));
    assert_eq!(next_attempt(&marks, 100000, 0), None);
    assert_eq!(gop_ms(&0x84080000u32.to_be_bytes(), false), Some(3599996));
    assert_eq!(gop_ms(&[255; 4], false), None);
}

#[test]
fn pure_rust_prefix_and_segment_validation_work_without_legacy_dvdnav() {
    let dir = crate::media_pipeline::scratch_dir("chapter-rescue", "owned-prefix");
    let make_gop = |secs: u32| -> [u8; 8] {
        let m = secs / 60;
        let s = secs % 60;
        let word = (m << 20) | 0x80000 | (s << 13);
        let b = word.to_be_bytes();
        [0, 0, 1, 184, b[0], b[1], b[2], b[3]]
    };
    let mut mpg = Vec::new();
    for s in 0..25u32 {
        mpg.extend_from_slice(&make_gop(s));
        mpg.extend_from_slice(&[0u8; 64]);
    }
    fs::write(dir.join("feature.mpg"), &mpg).unwrap();
    fs::write(dir.join("read-failure.txt"), "DVD read stalled for 180s").unwrap();
    let idx = json!({
        "title": 4,
        "set": 3,
        "identity": "test-disc-1",
        "chapter_count": 3,
        "expected_ms": 120_000,
        "pal": true,
        "navigation": false,
        "start_ms": [0, 40_000, 80_000]
    });
    let (part, origin) = prefix(&dir, &idx).expect("owned pure-Rust prefix validates");
    assert_eq!(origin, 0);
    assert_eq!(part.start, 0);
    assert!(part.end >= 20_000 && part.end <= 25_000);

    // Validate a later segment extracted by pure-Rust dvd_extract_segment.
    let seg_dir = dir.join("seg2");
    fs::create_dir_all(&seg_dir).unwrap();
    let mut seg_mpg = Vec::new();
    for s in 40..65u32 {
        seg_mpg.extend_from_slice(&make_gop(s));
        seg_mpg.extend_from_slice(&[0u8; 64]);
    }
    fs::write(seg_dir.join("feature.mpg"), &seg_mpg).unwrap();
    fs::write(
        seg_dir.join("start.json"),
        json!({"title": 4, "chapter": 2, "target": 40_000, "identity": "test-disc-1"}).to_string(),
    )
    .unwrap();
    let log = "dvd-reader: complete\nmain debug: dvd://D:/#4:2-4:3' successfully opened\nmain debug: EOF reached\n-- logger module stopped --\n";
    let (start, stop) =
        validated_segment(&seg_dir, &idx, origin, part.end, log).expect("owned segment validates");
    assert_eq!(start, 40_000);
    assert!(stop >= 62_000 && stop <= 65_000);

    // Retail DVD trailing exit cell (short VOBID clock reset at end of title)
    // must not invalidate a clean segment.
    for s in 10..14u32 {
        seg_mpg.extend_from_slice(&make_gop(s));
        seg_mpg.extend_from_slice(&[0u8; 64]);
    }
    fs::write(seg_dir.join("feature.mpg"), &seg_mpg).unwrap();
    let (start2, stop2) = validated_segment(&seg_dir, &idx, origin, part.end, log)
        .expect("segment with trailing exit-cell GOP reset must still validate");
    assert_eq!(start2, 40_000);
    assert!(stop2 >= 62_000 && stop2 <= 65_000);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
#[ignore = "Requires isolated test media"]
fn verify_review_join() {
    let path = PathBuf::from(std::env::var_os("DISC_DAMAGED_SAMPLE").unwrap());
    let mut j = Job::new(path.clone(), None);
    j.name = "Chapter review".into();
    let dir = j.local();
    fs::create_dir_all(&dir).unwrap();
    fs::copy(&path, dir.join("feature.mpg")).unwrap();
    let parts = [
        Part {
            dir: dir.clone(),
            start: 0,
            end: 1450,
        },
        Part {
            dir: dir.clone(),
            start: 10000,
            end: 11450,
        },
    ];
    let (tx, _) = std::sync::mpsc::channel();
    let cfg = Config {
        dest: dir.display().to_string(),
        ..Config::load()
    };
    let out = j
        .render_parts(
            &tx,
            &cfg,
            &json!({"audio_id":48512,"wide":true,"pal":false,"start_ms":[0,10000]}),
            &parts,
            11450,
        )
        .unwrap();
    assert!(media::probe(&out).unwrap().ticks > 24_000_000);
    assert_eq!(j.recovery_info().unwrap()["gaps"][0]["to_ms"], 10000);
    assert_eq!(j.saved, out);
    assert_eq!(
        crate::media_pipeline::mp4::read_mp4_title(&out)
            .unwrap()
            .as_deref(),
        Some("Chapter review")
    );
}
