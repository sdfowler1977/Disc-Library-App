fn episode_cut(idx: &V) -> bool {
    idx["batch"] == true
        && (idx["cell_layout"] == "branched" || idx["cell_layout"] == "continuous")
        && idx["exit_sector"].is_u64()
        && idx["range_start"] == 1
        && idx["range_end"] == idx["chapter_count"]
        && idx["episode_sectors"] == idx["sectors"]
        && idx["pal"] == false
}
fn prepare_episode(exe: &Path, job: &Path, idx: &V) -> R<()> {
    use std::io::{Seek, SeekFrom};
    let log = fs::read_to_string(job.join("reader.log")).msg()?;
    if !confirmed_span(idx, &log) {
        return Err("Unconfirmed episode span".into());
    }
    crate::playback::complete_read(job)?;
    let path = job.join("episode.m2v");
    run(ff(exe, job).args([
        "-i",
        "feature.mpg",
        "-map",
        "0:v:0",
        "-c:v",
        "copy",
        "-f",
        "mpeg2video",
        "episode.m2v",
        "-map",
        &selected(idx)?,
        "-c:a",
        "copy",
        "-bsf:a",
        "setts=pts=N*2880:dts=N*2880:duration=2880",
        "-f",
        "ac3",
        "program.ac3",
    ]))?;
    let mut file = File::options().read(true).write(true).open(&path).msg()?;
    let size = file.metadata().msg()?.len();
    let mut tail = Vec::new();
    file.seek(SeekFrom::End(-262144)).msg()?;
    file.read_to_end(&mut tail).msg()?;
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
    let mut removed = 0;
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
        file.set_len(size - removed).msg()?;
        drop(file);
        let b = end_gray(exe, job, "episode.m2v", true)?;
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
fn end_gray(exe: &Path, job: &Path, name: &str, raw: bool) -> R<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    let mut p = ff(exe, job);
    p.arg("-xerror");
    if raw {
        let mut f = File::open(job.join(name)).msg()?;
        let n = f.metadata().msg()?.len();
        let mut b = Vec::new();
        f.seek(SeekFrom::Start(n.saturating_sub(4 * 1024 * 1024)))
            .msg()?;
        f.read_to_end(&mut b).msg()?;
        let start = b
            .windows(4)
            .position(|x| x == [0, 0, 1, 179])
            .ok_or("No final sequence")?;
        fs::write(job.join("end-check.m2v"), &b[start..]).msg()?;
        p.args(["-f", "mpegvideo", "-i", "end-check.m2v"]);
    } else {
        p.args(["-sseof", "-3", "-i", name]);
    }
    let out = p
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "scale=64:36:flags=area,format=gray,settb=1/30,setpts=N",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "pipe:1",
        ])
        .output()
        .msg()?;
    if raw {
        let _ = fs::remove_file(job.join("end-check.m2v"));
    }
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr)
            .chars()
            .take(200)
            .collect());
    }
    Ok(out.stdout)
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
#[test]
fn short_fade_needs_darkening_and_source_agreement() {
    let mut a = vec![1; 12 * 2304];
    for (i, f) in a.chunks_exact_mut(2304).enumerate() {
        f[0] = 95 - 4 * i as u8;
    }
    assert!(matching_short_fade(&a, &a, 180));
    assert!(!matching_short_fade(&a, &a, 251));
    let mut b = a.clone();
    b[1] = 10;
    assert!(!matching_short_fade(&a, &b, 180));
    a[2304] = 96;
    assert!(!matching_short_fade(&a, &a, 180));
    assert!(!matching_short_fade(&a[2304..], &a, 180));
}
fn verified_episode_end(exe: &Path, job: &Path, gap: u64, cadence: Cadence) -> R<bool> {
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
        exe,
        job,
        if raw { "episode.m2v" } else { "feature.mpg" },
        raw,
    )?;
    let b = end_gray(exe, job, "encoded.mp4", false)?;
    let count = (gap as f64 / cadence.timing().2).ceil() as usize + 1;
    let count = if matched_fade(&a, &b, count) {
        count
    } else if count <= 12 && matching_short_fade(&a, &b, gap) {
        12
    } else {
        return Ok(false);
    };
    validate_dolby(job, exe, &idx)?;
    save(
        &job.join("episode-ending.json"),
        &json!({"matching_fade_frames":count,"video_after_audio_ms":gap}).to_string(),
    )?;
    Ok(true)
}
#[test]
fn episode_end_rejects_visible_or_missing_pictures() {
    let mut a = vec![1; 12 * 2304];
    let b = a.clone();
    assert!(matched_fade(&a, &b, 10));
    a[10 * 2304] = 200;
    assert!(!matched_fade(&a, &b, 10));
    assert!(!matched_fade(&b, &[], 10));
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
#[test]
fn shared_exit_requires_black_or_darkening() {
    let mut a = vec![0; 12 * 2304];
    assert!(terminal_fade(&a));
    for i in 0..12 {
        a[i * 2304] = 68 - i as u8 * 3;
    }
    assert!(terminal_fade(&a));
    assert!(!terminal_fade(&a[2304..]));
    a[8 * 2304] = 72;
    assert!(!terminal_fade(&a));
    for i in 0..12 {
        a[i * 2304] = 35;
    }
    assert!(!terminal_fade(&a));
    assert!(!terminal_fade(&vec![50; 12 * 2304]));
}
#[test]
#[ignore]
fn shared_episode_clock_live() {
    let Some(input) = std::env::var_os("DISC_LIVE_EPISODE") else {
        return;
    };
    let input = std::path::PathBuf::from(input);
    let job = std::path::PathBuf::from(std::env::var_os("DISC_LIBRARY_DATA").unwrap())
        .join("episode-audit");
    fs::create_dir(&job).unwrap();
    for name in ["feature.mpg", "reader.log", "selection.json", "complete"] {
        fs::copy(input.join(name), job.join(name)).unwrap();
    }
    let exe = std::path::PathBuf::from(std::env::var_os("DISC_FFMPEG").unwrap());
    let idx = read(&job.join("selection.json")).unwrap();
    assert!(episode_cut(&idx));
    let (frames, ms) = audit_program(&exe, &job, &idx).unwrap();
    eprintln!("episode audit {frames} pictures {ms} ms");
    assert!(frames > 0 && ms > 0);
    fs::remove_dir_all(job).unwrap();
}
