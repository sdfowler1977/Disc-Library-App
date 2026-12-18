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
    let end = *b.last().unwrap();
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
    let raw = fs::read_to_string(dir.join("reader.log")).msg()?;
    let (p, q) = program_path(&raw, idx).ok_or("No continuous DVD program")?;
    let marks = idx["start_ms"].as_array().ok_or("No chapter marks")?;
    if p != 1
        || q == 0
        || q >= marks.len()
        || idx["navigation"] != true
        || !dir.join("read-failure.txt").exists()
        || !raw.contains("cannot get next block") && !raw.contains("read failed")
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
    if !domain
        || !matched
        || start <= end
        || start.abs_diff(target) > 15000
        || stop > limit + 3000
        || stop <= start + 1500
    {
        return None;
    }
    let expected = marks.partition_point(|v| v.as_u64().unwrap_or(0) <= start + 1500);
    if !programs.contains(&expected)
        && !(expected > 0
            && programs.contains(&(expected - 1))
            && start.abs_diff(marks[expected - 1].as_u64()?) < 2000)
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
}
fn section_rate(path: &Path, pal: bool) -> &'static str {
    if pal {
        return "25";
    }
    let mut samples = Vec::new();
    if let Ok(f) = File::open(path) {
        let _ = f.take(12 * 1024 * 1024).read_to_end(&mut samples);
    }
    let (mut n, mut repeats) = (0usize, 0usize);
    for w in samples.windows(8) {
        if w[..4] == [0, 0, 1, 181] && w[4] >> 4 == 8 {
            n += 1;
            repeats += ((w[7] >> 1) & 1) as usize;
        }
    }
    if n > 0 && repeats * 4 <= n {
        "30000/1001"
    } else {
        "24000/1001"
    }
}
impl Job {
    pub(super) fn continue_movie(
        &mut self,
        tx: &Sender<Job>,
        drive: &Drive,
        idx: &Value,
        source: &Path,
        ff: &Path,
    ) -> R<PathBuf> {
        if idx["reader_audio"]!=128 {return Err("Please reread the disc with the selected soundtrack".into())}
        let (first, origin) = prefix(source, idx)?;
        let base = self.local().join(format!("chapter-recovery-{}",idx["audio_id"]));
        fs::create_dir_all(&base).msg()?;
        let vlc = program("DISC_VLC")?;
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
        while attempts < 24 && failures < 6 {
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
            let dir = base.join(format!("segment-{}", id()));
            fs::create_dir(&dir).msg()?;
            let path = dir.join("feature.mpg");
            save(&dir.join("start.json"),&json!({"title":title,"chapter":ch,"seek":seek,"target":target,"identity":drive.key}).to_string())?;
            let mut cmd = crate::playback::reader_command(
                &vlc,
                &dir,
                &drive.root,
                "dvd",
                title,
                ch as u64,
                last,
                seek,idx,
            )?;
            #[cfg(unix)]
            std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
            let mut task = Tasks(vec![cmd
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .msg()?]);
            attempts += 1;
            let mut last_read = (0, Instant::now());
            let mut checked = false;
            let mut early = false;
            let mut returned = None;
            loop {
                self.check()?;
                let size = file_count(&path);
                if size != last_read.0 {
                    last_read = (size, Instant::now())
                }
                if last_read.1.elapsed().as_secs() > 120 {
                    break;
                }
                if size > 0
                    && fs::read_to_string(dir.join("reader.log"))
                        .ok()
                        .is_some_and(|s| crate::playback::feature_log(&s).is_some())
                {
                    let since = returned.get_or_insert((size, Instant::now()));
                    if size.saturating_sub(since.0) > 2_000_000 || since.1.elapsed().as_secs() >= 6
                    {
                        break;
                    }
                }
                if !checked && size >= 6_000_000 {
                    if let Ok(t) = stamps(&path, pal, false) {
                        if let Some(&a) = t.first() {
                            let at = a.saturating_sub(origin);
                            if at <= end || at.abs_diff(target) > 15_000 {
                                early = true;
                                break;
                            }
                            checked = true;
                        }
                    }
                }
                let note = format!(
                    "Reading after damage · {:02}:{:02} · {} MB",
                    target / 60000,
                    target / 1000 % 60,
                    size / 1_000_000
                );
                let sectors = idx["sectors"].as_u64().unwrap_or(1).max(1);
                let fraction =
                    target as f32 / limit.max(1) as f32 + size as f32 / (sectors as f32 * 2048.);
                self.event(tx, "Recovering", fraction.min(0.99), &note);
                if task.0[0].try_wait().msg()?.is_some() {
                    break;
                }
                thread::sleep(Duration::from_millis(750));
            }
            drop(task);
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
            if right.saturating_sub(left) < 2000 {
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
                let mut c = crate::playback::reader_command(
                    &vlc,
                    &d,
                    &drive.root,
                    "dvd",
                    title,
                    1,
                    last,
                    Some(target),idx,
                )?;
                c.arg("--run-time=18");
                #[cfg(unix)]
                std::os::unix::process::CommandExt::process_group(&mut c, 0);
                let mut t = Tasks(vec![c
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()
                    .msg()?]);
                let began = Instant::now();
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
                while t.0[0].try_wait().msg()?.is_none() {
                    self.check()?;
                    if began.elapsed().as_secs() > 65
                        || file_count(&d.join("feature.mpg")) > 48_000_000
                    {
                        break;
                    }
                    thread::sleep(Duration::from_millis(300));
                }
                drop(t);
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
                if same
                    && fs::read_to_string(decode)
                        .is_ok_and(|s| s.trim_end().ends_with("progress=end"))
                    && media::probe(&path).is_ok_and(|v| {
                        (v.ticks / 10000).abs_diff(joined.iter().map(|p| p.end - p.start).sum())
                            <= 2500
                    })
                {
                    return Ok(path);
                }
            }
        }
        self.render_parts(tx, ff, idx, &joined, limit)
    }
    fn run_review(
        &mut self,
        tx: &Sender<Job>,
        mut cmd: Command,
        dir: &Path,
        progress: &Path,
        desc: &str,
        start: f32,
        weight: f32,
        ms: u64,
    ) -> R<()> {
        #[cfg(windows)]
        cmd.creation_flags(0x08000000);
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        let mut task = Tasks(vec![cmd
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(
                fs::OpenOptions::new()
                    .append(true)
                    .create(true)
                    .open(dir.join("review.log"))
                    .msg()?,
            )
            .spawn()
            .msg()?]);
        let began = Instant::now();
        loop {
            self.check()?;
            if let Some(status) = task.0[0].try_wait().msg()? {
                if status.success() {
                    return Ok(());
                }
                return Err(format!("{desc} failed. Readable segments retained."));
            }
            if began.elapsed().as_secs() > 7200 {
                return Err("Review timed out".into());
            }
            self.event(
                tx,
                "Recovering",
                start + weight * fraction(dir, progress.to_str().unwrap(), ms),
                desc,
            );
            thread::sleep(Duration::from_millis(500));
        }
    }
    fn render_parts(
        &mut self,
        tx: &Sender<Job>,
        ff: &Path,
        idx: &Value,
        parts: &[Part],
        limit: u64,
    ) -> R<PathBuf> {
        let root = self.recovery_folder();
        fs::create_dir_all(&root).msg()?;
        let stamp = id();
        let work = self.local().join(format!("review-{stamp}"));
        fs::create_dir(&work).msg()?;
        let mut manifest = String::from("ffconcat version 1.0\n");
        let mut spans = Vec::new();
        let mut pos = 0;
        let mut total = 0;
        let mut gaps = Vec::new();
        let mut report=String::from("Incomplete DVD recovery\n\nOnly for review. Skips unavailable material. Times below are estimates from the DVD clock. Check for sound loss, picture damage or sync changes around the joins.\n");
        let add_gap = |a: u64, b: u64, at: u64, report: &mut String, gaps: &mut Vec<Value>| {
            if b > a {
                let chapter = idx["start_ms"]
                    .as_array()
                    .map(|m| m.partition_point(|v| v.as_u64().unwrap_or(0) <= a))
                    .unwrap_or(0);
                report.push_str(&format!(
                    "\nChapter {} is missing about {}.{:03} seconds, from {} to {} on the DVD. Review the join around {} in this copy.\n",
                    chapter, (b-a)/1000,(b-a)%1000, gap_clock(a),gap_clock(b),gap_clock(at)
                ));
                gaps.push(json!({"from_ms":a,"to_ms":b,"approximate_seconds":a/1000,"approximate_chapter":chapter,"review_ms":at,"search_query":format!("{} official movie clip scene DVD chapter {chapter}",self.title())}));
            }
        };
        let audio = crate::playback::reader_audio(idx).ok_or("Missing audio")? & 255;
        for (i, p) in parts.iter().enumerate() {
            if p.start < pos || p.end <= p.start || p.end > limit + 3000 {
                return Err("Overlapping DVD clocks".into());
            }
            add_gap(pos, p.start, total, &mut report, &mut gaps);
            spans.push(json!({"from_ms":p.start,"to_ms":p.end,"review_ms":total,"source_bytes":file_count(&p.dir.join("feature.mpg"))}));
            total += p.end - p.start;
            pos = p.end;
            manifest.push_str(&format!("file part{i}.mp4\n"));
        }
        if pos + 3000 < limit {
            add_gap(pos, limit, total, &mut report, &mut gaps)
        }
        save(&work.join("parts.txt"), &manifest)?;
        let mut elapsed = 0u64;
        let hw = Config::load().hw;
        let wide = idx["wide"] == true;
        let h = if idx["pal"] == true { 576 } else { 480 };
        let w = if wide {
            if h == 576 {
                1024
            } else {
                854
            }
        } else {
            h * 4 / 3
        };
        let fps = section_rate(&parts[0].dir.join("feature.mpg"), h == 576);
        let q = crate::quality::Quality::parse("high", "balanced")?;
        let mut encoder = q.select_encoder(ff, hw, w, h, false, fps);
        for (i, p) in parts.iter().enumerate() {
            let progress = format!("render{i}.txt");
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
            let output = format!("part{i}.mp4");
            // Decode with concealment only for this visibly incomplete copy.
            loop {
                let mut c = Command::new(ff);
                c.args([
                    "-nostdin",
                    "-y",
                    "-nostats",
                    "-v",
                    "error",
                    "-progress",
                    &progress,
                ]);
                encoder.input(&mut c);
                c.args(["-fflags","+genpts+discardcorrupt","-err_detect","ignore_err","-ec","guess_mvs+deblock","-f","mpeg","-i"]).arg(&input)
                .args(["-map","0:v:0","-map",&format!("0:i:0x{audio:x}"),
                  "-vf",&format!("bwdif=mode=send_frame:deint=interlaced,scale={w}:{h}:flags=spline,setsar=1,settb=1/120000,setpts=N*120000/({fps}),format=nv12{}",encoder.upload()),
                  "-fps_mode","cfr","-r",fps,"-af","aresample=48000,asetpts=N/SR/TB","-ac","2","-c:a","aac","-b:a","192k","-t",&format!("{:.3}",duration as f64/1000.)]);
                q.apply_encoder(&mut c, encoder, h, false);
                c.args(["-g", "48", "-shortest", &output]);
                let desc = format!("Review copy · section {} of {}", i + 1, parts.len());
                let result = self.run_review(
                    tx,
                    c,
                    &work,
                    Path::new(&progress),
                    &desc,
                    0.8 * elapsed as f32 / total as f32,
                    0.8 * duration as f32 / total as f32,
                    duration,
                );
                self.check()?;
                if result.is_err() && encoder != crate::quality::Encoder::Cpu && i == 0 {
                    encoder = crate::quality::Encoder::Cpu;
                    continue;
                }
                result?;
                let info = media::probe(&work.join(&output))?;
                if (info.ticks / 10000).abs_diff(duration) > 2500 {
                    return Err("Review section length changed".into());
                }
                break;
            }
            elapsed += duration;
        }
        let temp = root.join(format!("{stamp}.part.mp4"));
        let mut mux = crate::quality::command(ff);
        mux.args([
            "-progress",
            "mux.txt",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            "parts.txt",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-bsf:a",
            "setts=pts=N*1024:dts=N*1024:duration=1024",
            "-metadata",
            "title=INCOMPLETE DVD RECOVERY",
        ])
        .arg(&temp);
        self.run_review(
            tx,
            mux,
            &work,
            Path::new("mux.txt"),
            "Assembling playable chapters",
            0.8,
            0.04,
            total,
        )?;
        let mut dec = crate::quality::command(ff);
        dec.args(["-progress", "decode.txt", "-i"])
            .arg(&temp)
            .args([
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-fps_mode",
                "passthrough",
                "-f",
                "null",
                "-",
            ]);
        self.run_review(
            tx,
            dec,
            &work,
            Path::new("decode.txt"),
            "Checking review picture and sound",
            0.84,
            0.16,
            total,
        )?;
        let info = media::probe(&temp)?;
        if (info.ticks / 10000).abs_diff(total) > 2500
            || info.video != 0x34363248
            || info.audio != 0x1610
        {
            return Err("Chapter review did not verify".into());
        }
        let name = format!(
            "Incomplete-{}-{stamp}.mp4",
            clean(&self.title()).chars().take(40).collect::<String>()
        );
        let out = root.join(&name);
        self.check()?;
        publish(&temp, &out)?;
        save(&root.join(format!("{stamp}-Recovery.txt")), &report)?;
        save(
            &root.join("Chapter gaps.json"),
            &serde_json::to_string_pretty(&json!({"gaps":gaps,"segments":spans,"incomplete":true}))
                .map_err(|e| e.to_string())?,
        )?;
        save(&root.join("Recovery.txt"), &report)?;
        save(&root.join("latest.txt"), &name)?;
        if self.look_for_scenes(tx, &root).is_err() {
            self.check()?;
        }
        crate::reliability::step(self, "chapter_review", "");
        for i in 0..parts.len() {
            let _ = fs::remove_file(work.join(format!("part{i}.mp4")));
            let _ = fs::remove_file(work.join(format!("feature{i}.mpg")));
        }
        Ok(out)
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
    let ff = program("DISC_FFMPEG")?;
    let (tx, _) = std::sync::mpsc::channel();
    job.trigger = "retry";
    job.event(&tx, "Recovering", 0., "Recovering accessible chapters");
    job.persist()?;
    crate::reliability::begin(&mut job, &Config::load(), true);
    let result = job.continue_movie(&tx, &drive, &idx, &dir, &ff);
    let note = match &result {
        Ok(_) => "Incomplete DVD · Later chapters recovered in Videos. Safe to eject.",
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
    let out = j
        .render_parts(
            &tx,
            &program("DISC_FFMPEG").unwrap(),
            &json!({"audio_id":48512,"wide":true,"pal":false,"start_ms":[0,10000]}),
            &parts,
            11450,
        )
        .unwrap();
    assert!(media::probe(&out).unwrap().ticks > 24_000_000);
    assert_eq!(j.recovery_info().unwrap()["gaps"][0]["to_ms"], 10000);
    assert!(j.saved.as_os_str().is_empty());
}
