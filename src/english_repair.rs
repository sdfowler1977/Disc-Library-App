// Requests reference saved receipts, never an arbitrary destination from an incoming disc.
fn stale_sound_request_in(cache_root: &Path, req: &Record) -> bool {
    let Some(key) = req["job"]
        .as_str()
        .filter(|s| !s.is_empty() && s.bytes().all(|c| c == b'-' || c.is_ascii_digit()))
    else {
        return true;
    };
    let mut dir = cache_root.join(key);
    if let Some(i) = req["program"].as_u64().filter(|i| *i > 0) {
        dir = dir.join("programs").join(i.to_string());
    }
    if !dir.is_dir() {
        return true;
    }
    let Some(old) = saved_job(&dir) else {
        return true;
    };
    if old.saved.as_os_str().is_empty() {
        return true;
    }
    if old.saved.is_file() {
        return false;
    }
    // Only retire when the target volume/root is mounted and the MP4 is actually gone,
    // so a temporarily disconnected network drive does not prematurely retire a valid request.
    old.saved.ancestors().last().is_none_or(|root| root.exists())
}
fn sound_requests(d: &Drive) -> Vec<PathBuf> {
    let mut paths = vec![];
    if d.key.is_empty() || d.kind != "DVD" {
        return paths;
    }
    let Ok(items) = fs::read_dir(home().join("audio-repairs")) else {
        return paths;
    };
    let cache_root = home().join("cache");
    for item in items.flatten() {
        let p = item.path();
        if p.extension().is_some_and(|x| x == "json") {
            if let Ok(v) = record(&p) {
                if stale_sound_request_in(&cache_root, &v) {
                    let _ = publish(&p, &p.with_extension("stale"));
                    continue;
                }
                if v["identity"] == d.key {
                    paths.push(p)
                }
            }
        }
    }
    paths.sort();
    paths
}
pub(crate) fn sound_pending(d: &Drive) -> bool {
    !sound_requests(d).is_empty()
}
fn sound_source(req: &Record, d: &Drive) -> R<(PathBuf, Job, Record)> {
    let key = req["job"]
        .as_str()
        .filter(|s| !s.is_empty() && s.bytes().all(|c| c == b'-' || c.is_ascii_digit()))
        .ok_or("Invalid original job")?;
    let mut dir = home().join("cache").join(key);
    if let Some(i) = req["program"].as_u64().filter(|i| *i > 0) {
        dir = dir.join("programs").join(i.to_string());
    }
    let old = saved_job(&dir).ok_or("Original job missing")?;
    let proof = record(&dir.join("queen-proof.json"))?;
    if old.drive.as_ref().is_none_or(|x| x.key != d.key)
        || proof["queen"]["selection"]["identity"] != d.key
        || proof["name"] != old.name
        || req["name"] != old.name
        || req["audio_hash"] != proof["audio_hash"]
        || file_count(&old.saved) != proof["bytes"]
        || !old.saved.is_file()
    {
        return Err("Saved copy or disc changed. Check the audio repair request.".into());
    }
    Ok((dir, old, proof))
}
fn sound_selection(all: &[Record], old: &Record) -> R<Record> {
    let base = all
        .iter()
        .find(|v| v["title"] == old["title"])
        .ok_or("Original DVD title unavailable")?;
    let mut pick = if old["batch"] == true {
        crate::playback::batch_selection(
            base,
            old["range_start"].as_u64().unwrap_or(1) as usize,
            old["range_end"]
                .as_u64()
                .or(base["chapter_count"].as_u64())
                .ok_or("No chapters")? as usize,
        )?
    } else {
        base.clone()
    };
    for k in [
        "title",
        "set",
        "first_sector",
        "sectors",
        "chapter_count",
        "start_ms",
        "expected_ms",
        "wide",
        "pal",
        "tracks",
    ] {
        if pick[k] != old[k] {
            return Err(format!("DVD differs from saved program ({k})"));
        }
    }
    pick["identity"] = old["identity"].clone();
    crate::playback::prefer_english(&mut pick);
    if pick["language"] != "eng"
        || pick["tracks"]
            .as_array()
            .is_none_or(|a| a.iter().filter(|t| t["lang"] == 25966).count() != 1)
    {
        return Err("Need a unique English main soundtrack".into());
    }
    Ok(pick)
}
impl Job {
    fn sound_cmd(&self, cmd: &mut Command, dir: &Path) -> R<()> {
        #[cfg(windows)]
        cmd.creation_flags(0x08000000);
        let mut tasks = Tasks(vec![cmd
            .current_dir(dir)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(File::create(dir.join("audio-process.log")).msg()?)
            .spawn()
            .msg()?]);
        loop {
            self.check()?;
            if let Some(status) = tasks.0[0].try_wait().msg()? {
                if !status.success() {
                    return Err(child_error(dir, "audio-process.log"));
                }
                return Ok(());
            }
            thread::sleep(Duration::from_millis(250));
        }
    }
    fn sound_remux(
        &mut self,
        tx: &Sender<Job>,
        dir: &Path,
        src: &Path,
        proof: &mut Record,
        exe: &Path,
    ) -> R<PathBuf> {
        let ff = || {
            let mut c = Command::new(exe);
            c.args(["-nostdin", "-v", "error", "-xerror", "-y"]);
            c
        };
        let ms = crate::planner::dolby_duration(&dir.join("english.ac3"))?;
        if ms < 1000
            || proof["audio_ms"]
                .as_u64()
                .is_none_or(|n| n.abs_diff(ms) > 96)
            || proof["audio_delay_ms"].as_u64().unwrap_or_default() != 0
        {
            return Err("English soundtrack timing needs review".into());
        }
        let hash = format!("SHA256={}", crate::net::digest(&dir.join("english.ac3"))?);
        if proof["audio_hash"] == hash {
            return Err("Selected audio matches the rejected track".into());
        }
        self.event(
            tx,
            "Checking",
            0.,
            "Checking English audio and copying original video",
        );
        self.sound_cmd(
            ff().arg("-i").arg(src).args([
                "-err_detect",
                "crccheck+explode",
                "-i",
                "english.ac3",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "0",
                "-map_chapters",
                "0",
                "-c:v",
                "copy",
                "-c:a:0",
                "aac",
                "-ac:a:0",
                "2",
                "-b:a:0",
                "224k",
                "-c:a:1",
                "copy",
                "-metadata:s:a:0",
                "language=eng",
                "-metadata:s:a:1",
                "language=eng",
                "-disposition:a:0",
                "default",
                "-disposition:a:1",
                "0",
                "corrected.mp4",
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-f",
                "hash",
                "video-before.sha",
                "-map",
                "0:a:1",
                "-c",
                "copy",
                "-f",
                "hash",
                "old-audio.sha",
            ]),
            dir,
        )?;
        let get = |p: &str| {
            fs::read_to_string(dir.join(p))
                .map(|x| x.trim().to_string())
                .msg()
        };
        if proof["audio_hash"] != get("old-audio.sha")? {
            return Err("Existing audio changed since the scan".into());
        }
        self.event(
            tx,
            "Verifying",
            0.,
            "Verifying unchanged video and both English tracks",
        );
        self.sound_cmd(
            ff().args([
                "-i",
                "corrected.mp4",
                "-map",
                "0:v:0",
                "-c",
                "copy",
                "-f",
                "hash",
                "video-after.sha",
                "-map",
                "0:a:1",
                "-c",
                "copy",
                "-f",
                "hash",
                "new-audio.sha",
                "-map",
                "0:a:0",
                "-map",
                "0:a:1",
                "-f",
                "null",
                "-",
            ]),
            dir,
        )?;
        let output = dir.join("corrected.mp4");
        let info = media::probe(&output)?;
        if get("new-audio.sha")? != hash
            || get("video-before.sha")? != get("video-after.sha")?
            || proof["video_ms"]
                .as_u64()
                .is_none_or(|n| n.abs_diff(info.ticks as u64 / 10000) > 1000)
        {
            return Err("Audio repair verification failed".into());
        }
        proof["audio_hash"] = hash.into();
        proof["audio_ms"] = ms.into();
        proof["bytes"] = file_count(&output).into();
        proof["video_sha"] = get("video-after.sha")?.into();
        Ok(output)
    }

    fn restore_sound(&mut self, tx: &Sender<Job>, cfg: &Config, d: &Drive) -> R<()> {
        let requests = sound_requests(d);
        let exe = program("DISC_FFMPEG")?;
        let permit = READER.lock().map_err(|_| "Reader unavailable")?;
        if !drives().contains(d) {
            return Err("Insert the original DVD".into());
        }
        let (all, _) = crate::playback::title_inventory(&d.root)?;
        let settings = crate::library::Settings::load(Path::new(&cfg.dest));
        for request in &requests {
            self.check()?;
            let req = record(request)?;
            let (folder, old, mut proof) = sound_source(&req, d)?;
            let src = &old.saved;
            if !src.starts_with(&settings.movies) && !src.starts_with(&settings.tv) {
                return Err("Original library folder changed".into());
            }
            let idx = sound_selection(&all, &proof["queen"]["selection"])?;
            self.name = format!("English audio · {}", old.name);
            let dir = self.local().join(format!("sound-{}", id()));
            fs::create_dir_all(&dir).msg()?;
            reserve(&dir, file_count(src) + 20_000_000_000)?;
            save(&dir.join("sound-only"), "1")?;
            self.event(
                tx,
                "Reading",
                0.,
                "Reading English soundtrack from original DVD",
            );
            self.read_title(tx, cfg, d, &dir, Some(&idx))?;
            let actual = record(&dir.join("selection.json"))?;
            if actual["reader_audio"] != 128
                || actual["language"] != "eng"
                || actual["audio_id"] != idx["audio_id"]
                || actual["title"] != idx["title"]
            {
                return Err("English audio selection changed".into());
            }
            self.sound_cmd(
                Command::new(&exe).args([
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    "feature.mpg",
                    "-map",
                    "0:i:0x80",
                    "-c",
                    "copy",
                    "-f",
                    "ac3",
                    "-n",
                    "english.ac3",
                ]),
                &dir,
            )?;
            let before = fs::metadata(src).msg()?;
            let output = self.sound_remux(tx, &dir, src, &mut proof, &exe)?;
            let backup = src.with_extension(format!("mp4.{}.backup", id()));
            let tmp = src.with_extension(format!("mp4.{}.part", id()));
            proof["audio_backup"] = serde_json::json!(backup);
            proof["audio_repair"] = actual;
            let receipt = folder.join("queen-proof.json");
            save(
                &dir.join("prior.json"),
                &fs::read_to_string(&receipt).msg()?,
            )?;
            save(&dir.join("corrected.json"), &proof.to_string())?;
            let mut last = Instant::now();
            let result = copy_and_verify(
                &output,
                &tmp,
                File::open(&output).msg()?,
                File::create_new(&tmp).msg()?,
                file_count(&output),
                |pct| {
                    self.check()?;
                    if pct < 1. && last.elapsed() < Duration::from_millis(500) {
                        return Ok(());
                    }
                    last = Instant::now();
                    self.event(
                        tx,
                        "Saving",
                        pct,
                        "Copying and verifying repaired audio on the network",
                    );
                    Ok(())
                },
            );
            if let Err(e) = result {
                let _ = fs::remove_file(&tmp);
                return Err(e);
            }
            self.check()?;
            let now = fs::metadata(src).msg()?;
            if before.len() != now.len()
                || before.modified().msg()? != now.modified().msg()?
                || record(&receipt)? != record(&dir.join("prior.json"))?
            {
                return Err("The library changed during repair".into());
            }
            swap_sound(src, &tmp, &backup, &receipt, &proof)?;
            self.saved = src.clone();
            publish(request, &request.with_extension("done"))?;
            remove_saved_media(&dir);
            let _ = fs::remove_file(output);
            let _ = fs::remove_file(dir.join("english.ac3"));
        }
        drop(permit);
        let mut note = format!(
            "{} English audio repairs verified · original files backed up",
            requests.len()
        );
        if cfg.eject {
            let event = release_disc(d);
            crate::reliability::step(self, event, "");
            if event != "ejected" {
                note.push_str(" · Check tray")
            }
        }
        self.event(tx, "Saved", 1., &note);
        Ok(())
    }
}
fn swap_sound(src: &Path, tmp: &Path, backup: &Path, receipt: &Path, proof: &Record) -> R<()> {
    publish(src, backup)?;
    if let Err(e) = publish(tmp, src) {
        publish(backup, src)?;
        return Err(e);
    }
    if let Err(e) = save(receipt, &proof.to_string()) {
        publish(src, tmp)?;
        publish(backup, src)?;
        return Err(e);
    }
    Ok(())
}
#[test]
fn repair_swap_rollback_and_backup() {
    let dir = std::env::temp_dir().join(id());
    fs::create_dir(&dir).unwrap();
    let (src, tmp, bak, r) = (dir.join("a"), dir.join("b"), dir.join("c"), dir.join("r"));
    fs::write(&src, "before").unwrap();
    assert!(swap_sound(&src, &tmp, &bak, &r, &Record::Null).is_err());
    assert_eq!(fs::read(&src).unwrap(), b"before");
    fs::write(&tmp, "after").unwrap();
    assert!(swap_sound(
        &src,
        &tmp,
        &bak,
        &dir.join("missing/receipt"),
        &Record::Null
    )
    .is_err());
    assert_eq!(fs::read(&src).unwrap(), b"before");
    swap_sound(&src, &tmp, &bak, &r, &Record::Null).unwrap();
    assert_eq!(fs::read(&src).unwrap(), b"after");
    assert_eq!(fs::read(&bak).unwrap(), b"before");
    fs::remove_dir_all(dir).unwrap();
}
#[test]
#[ignore]
fn repair_english_packet_copy() {
    let dir = std::env::temp_dir().join(id());
    fs::create_dir(&dir).unwrap();
    let exe = program("DISC_FFMPEG").unwrap();
    let mut j = Job::default();
    let (tx, _rx) = std::sync::mpsc::channel();
    j.sound_cmd(
        Command::new(&exe).args([
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=size=320x180:rate=24:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:r=48000:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=f=880:r=48000:d=4",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "1:a",
            "-c:v",
            "libx264",
            "-c:a:0",
            "aac",
            "-c:a:1",
            "ac3",
            "test.mp4",
            "-map",
            "2:a",
            "-c",
            "ac3",
            "english.ac3",
        ]),
        &dir,
    )
    .unwrap();
    j.sound_cmd(
        Command::new(&exe).args([
            "-v",
            "error",
            "-i",
            "test.mp4",
            "-map",
            "0:a:1",
            "-c",
            "copy",
            "-f",
            "hash",
            "original.sha",
        ]),
        &dir,
    )
    .unwrap();
    let mut proof = serde_json::json!({"audio_ms":4000,"video_ms":4000,"audio_hash":fs::read_to_string(dir.join("original.sha")).unwrap().trim()});
    let original = dir.join("test.mp4");
    let out = j
        .sound_remux(&tx, &dir, &original, &mut proof, &exe)
        .unwrap();
    assert!(file_count(&out) > 0);
    assert!(j
        .sound_remux(&tx, &dir, &original, &mut proof, &exe)
        .is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
#[ignore]
fn check_saved_sound_editions() {
    let Some(root) = std::env::var_os("DISC_SOUND_RECEIPTS") else {
        return;
    };
    let mut count = 0;
    for file in fs::read_dir(root).unwrap().flatten() {
        let old = record(&file.path()).unwrap()["queen"]["selection"].clone();
        let Some(fixture) = (match old["disc"].as_str().unwrap_or("") {
            "DEXTER_SEASON_1_DISC_1" => Some("DISC_SHARED_EXIT"),
            "DEXTER_SEASON_1_DISC_2" => Some("DISC_DISC_TWO"),
            "FROSTY_THE_SNOWMAN" => Some("DISC_FROST_EDITION"),
            _ => None,
        }) else {
            continue;
        };
        let path = PathBuf::from(std::env::var_os(fixture).unwrap());
        let (all, _) = crate::playback::title_inventory(&path).unwrap();
        let pick = sound_selection(&all, &old).unwrap();
        assert_eq!(pick["language"], "eng");
        let mut bad = old.clone();
        bad["sectors"] = 0.into();
        assert!(sound_selection(&all, &bad).is_err());
        count += 1;
    }
    assert_eq!(count, 4);
}

#[test]
fn stale_sound_request_detects_missing_job_or_mp4() {
    let dir = std::env::temp_dir().join(format!("stale-repair-{}", id()));
    let cache = dir.join("cache");
    fs::create_dir_all(&cache).unwrap();
    let req = serde_json::json!({"job": "12345-1", "program": 0, "identity": "disc-A"});
    assert!(stale_sound_request_in(&cache, &req));
    let job_dir = cache.join("12345-1");
    fs::create_dir_all(&job_dir).unwrap();
    assert!(stale_sound_request_in(&cache, &req));
    let mp4 = dir.join("movie.mp4");
    fs::write(&mp4, b"mp4").unwrap();
    let drv = r"D:\";
    let mut j = Job::new(PathBuf::from(drv), None);
    j.phase = "Saved".into();
    j.saved = mp4.clone();
    save(
        &job_dir.join("job"),
        &format!("Movie\nLABEL\n{drv}\n\n{}\nSaved\n\n0\n", mp4.display()),
    )
    .unwrap();
    assert!(!stale_sound_request_in(&cache, &req));
    fs::remove_file(&mp4).unwrap();
    assert!(stale_sound_request_in(&cache, &req));
    fs::remove_dir_all(dir).unwrap();
}