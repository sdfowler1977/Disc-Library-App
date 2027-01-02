fn episode_cut(idx: &V) -> bool {
    idx["batch"] == true
        && (idx["cell_layout"] == "branched" || idx["cell_layout"] == "continuous")
        && idx["exit_sector"].is_u64()
        && idx["range_start"] == 1
        && idx["range_end"] == idx["chapter_count"]
        && idx["episode_sectors"] == idx["sectors"]
        && idx["pal"] == false
}
fn prepare_episode(job: &Path, idx: &V) -> R<()> {
    let log = fs::read_to_string(job.join("reader.log")).msg()?;
    if !confirmed_span(idx, &log) {
        return Err("Unconfirmed episode span".into());
    }
    crate::playback::complete_read(job)?;
    let source = job.join("feature.mpg");
    // The picture and the sound are taken out of the program stream in
    // process, so the cut keeps the bytes that sit on the disc.
    crate::media_pipeline::ps::write_video_stream(&source, 0, &job.join("episode.m2v"))?;
    let pid = selected(idx)?;
    let pid = u8::from_str_radix(pid.trim_start_matches("0:i:0x"), 16)
        .map_err(|_| "Missing DVD audio selection".to_string())?;
    crate::media_pipeline::ps::write_audio_stream(&source, pid, &job.join("program.ac3"))?;
    let mut data = fs::read(job.join("episode.m2v")).msg()?;
    let mut removed = 0u64;
    {
        let tail = &data[data.len().saturating_sub(262144)..];
        let pic = tail
            .windows(4)
            .rposition(|x| x == [0, 0, 1, 0])
            .ok_or("Missing DVD picture")?;
        let slices = |bytes: &[u8]| {
            bytes
                .windows(4)
                .filter(|x| x[..3] == [0, 0, 1] && (1..=30).contains(&x[3]))
                .map(|x| x[3])
                .max()
        };
        if matches!(slices(&tail[pic..]), Some(1..=29)) {
            let prev = tail[..pic]
                .windows(4)
                .rposition(|x| x == [0, 0, 1, 0])
                .ok_or("Missing prior frame")?;
            if slices(&tail[prev..pic]) != Some(30) || tail.len() - pic > 65536 {
                return Err("Incomplete final episode pictures".into());
            }
            let cut = tail[prev..pic]
                .windows(4)
                .position(|x| x == [0, 0, 1, 179])
                .map(|i| i + prev)
                .unwrap_or(pic);
            removed = (tail.len() - cut) as u64;
            data.truncate(data.len() - removed as usize);
            fs::write(job.join("episode.m2v"), &data).msg()?;
        }
    }
    if removed > 0 {
        let b = end_gray(job, "episode.m2v", true)?;
        if !terminal_fade(&b) {
            return Err("Incomplete final picture outside a confirmed fade or black ending".into());
        }
    }
    let hash = crate::net::digest(&job.join("program.ac3"))?;
    save(&job.join("source.sha"), &format!("SHA256={hash}\n"))?;
    save(
        &job.join("episode-clock.json"),
        &json!({"incomplete_black_tail_bytes":removed,"dolby_sha256":hash}).to_string(),
    )
}
fn end_gray(job: &Path, name: &str, raw: bool) -> R<Vec<u8>> {
    // The ending of the file is read on its own, so a long film does not
    // have to be held in memory to have its last pictures looked at.
    const PICTURES: usize = 64;
    if raw {
        crate::media_pipeline::analysis::elementary_gray_tail(&job.join(name), PICTURES, 64, 36)
    } else {
        crate::media_pipeline::analysis::gray_tail(&job.join(name), PICTURES, 64, 36)
    }
}
fn matched_fade(a: &[u8], b: &[u8], count: usize) -> bool {
    if count < 3 || a.len() < count * 2304 || b.len() < count * 2304 {
        return false;
    }
    let mut prev = 255u8;
    for (x, y) in a
        .rchunks_exact(2304)
        .zip(b.rchunks_exact(2304))
        .take(count)
        .rev()
    {
        let peak = *x.iter().max().unwrap();
        if peak > 85
            || peak > prev.saturating_add(5)
            || x.iter().map(|&n| n as usize).sum::<usize>() > 2304 * 3
            || x.iter().zip(y).any(|(&u, &v)| u.abs_diff(v) > 15)
        {
            return false;
        }
        prev = peak;
    }
    prev <= 40
}
// A short fade can end before absolute black. Require a longer, strictly
// darkening reference and tighter agreement than the near-black check.
fn matching_short_fade(a: &[u8], b: &[u8], gap: u64) -> bool {
    if !(101..=250).contains(&gap)
        || [a, b]
            .iter()
            .any(|s| s.len() < 12 * 2304 || s.len() % 2304 != 0)
    {
        return false;
    }
    let mut start = 0;
    let mut prev = 255;
    for (i, (x, y)) in a
        .rchunks_exact(2304)
        .zip(b.rchunks_exact(2304))
        .take(12)
        .rev()
        .enumerate()
    {
        let peak = *x.iter().max().unwrap();
        let sum = |p: &[u8]| p.iter().map(|&n| n as usize).sum::<usize>();
        if peak > 100
            || peak >= prev
            || sum(x) > 3 * 2304
            || sum(y) > 4 * 2304
            || x.iter().zip(y).any(|(&u, &v)| u.abs_diff(v) > 5)
        {
            return false;
        }
        if i == 0 {
            start = peak
        }
        prev = peak;
    }
    prev <= 55 && start - prev >= 30
}
fn verified_episode_end(job: &Path, gap: u64, cadence: Cadence) -> R<bool> {
    let Ok(idx) = read(&job.join("selection.json")) else {
        return Ok(false);
    };
    if idx["batch"] != true
        || idx["pal"] != false
        || idx["chapter_count"].as_u64().unwrap_or(0) < 3
        || !confirmed_span(
            &idx,
            &fs::read_to_string(job.join("reader.log")).unwrap_or_default(),
        )
    {
        return Ok(false);
    }
    let raw = episode_cut(&idx);
    let a = end_gray(
        job,
        if raw { "episode.m2v" } else { "feature.mpg" },
        raw,
    )?;
    let b = end_gray(job, "encoded.mp4", false)?;
    let count = (gap as f64 / cadence.timing().2).ceil() as usize + 1;
    let count = if matched_fade(&a, &b, count) {
        count
    } else if count <= 12 && matching_short_fade(&a, &b, gap) {
        12
    } else {
        return Ok(false);
    };
    validate_dolby(job, &idx)?;
    save(
        &job.join("episode-ending.json"),
        &json!({"matching_fade_frames":count,"video_after_audio_ms":gap}).to_string(),
    )?;
    Ok(true)
}

fn terminal_fade(a: &[u8]) -> bool {
    if a.len() < 12 * 2304 || a.len() % 2304 != 0 {
        return false;
    }
    let tail = &a[a.len() - 12 * 2304..];
    if tail.iter().all(|&x| x <= 12) {
        return true;
    }
    let first = *tail[..2304].iter().max().unwrap();
    let last = *tail[11 * 2304..].iter().max().unwrap();
    first.saturating_sub(last) >= 20 && matched_fade(tail, tail, 12)
}
