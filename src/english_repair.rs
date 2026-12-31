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
    fn sound_remux(
        &mut self,
        tx: &Sender<Job>,
        dir: &Path,
        src: &Path,
        proof: &mut Record,
        selection: &Record,
    ) -> R<PathBuf> {
        let english = dir.join("english.ac3");
        let ms = crate::planner::dolby_duration(&english)?;
        if ms < 1000
            || proof["audio_ms"]
                .as_u64()
                .is_none_or(|n| n.abs_diff(ms) > 96)
            || proof["audio_delay_ms"].as_u64().unwrap_or_default() != 0
        {
            return Err("English soundtrack timing needs review".into());
        }
        let hash = format!("SHA256={}", crate::net::digest(&english)?);
        if proof["audio_hash"] == hash {
            return Err("Selected audio matches the rejected track".into());
        }
        // The track that was delivered must still be the one the scan read,
        // so a film that changed on the network is caught before anything is
        // written.
        let delivered = crate::media_pipeline::analysis::audio_track_digests(src)?;
        let rejected = proof["audio_hash"].as_str().unwrap_or_default();
        if !delivered.iter().any(|digest| digest == rejected) {
            return Err("Existing audio changed since the scan".into());
        }
        let picture = crate::media_pipeline::analysis::video_track_digest(src)?;
        self.event(
            tx,
            "Checking",
            0.,
            "Checking English audio and copying original video",
        );
        let output = dir.join("corrected.mp4");
        let duration = proof["video_ms"].as_u64().unwrap_or_default();
        // The chapters of the film are the chapters of the disc, cut to the
        // number the delivery holds, so the repaired file keeps the chapters
        // the film was saved with.
        let mut marks: Vec<u64> = selection["start_ms"]
            .as_array()
            .map(|marks| marks.iter().filter_map(|mark| mark.as_u64()).collect())
            .unwrap_or_default();
        if let Some(count) = proof["chapters"].as_u64() {
            marks.truncate(count as usize);
        }
        let chapters = marks
            .iter()
            .enumerate()
            .map(|(index, mark)| crate::media_pipeline::MarkerSpan {
                start_ms: *mark,
                end_ms: marks.get(index + 1).copied().unwrap_or(duration),
                kind: crate::media_pipeline::types::MarkerKind::Chapter,
                label: format!("Chapter {:02}", index + 1),
            })
            .collect();
        let tags = crate::media_pipeline::MediaTags {
            title: proof["name"].as_str().unwrap_or_default().to_owned(),
            ..crate::media_pipeline::MediaTags::default()
        };
        crate::media_pipeline::mux::mux_delivery(&crate::media_pipeline::mux::MuxRequest {
            video: src,
            audio: vec![crate::media_pipeline::mux::AudioTrack {
                name: "English Dolby Digital",
                language: *b"eng",
                path: &english,
            }],
            subtitles: Vec::new(),
            chapters,
            tags,
            output: &output,
            audio_lead_ms: 0,
            audio_name: "English Dolby Digital",
            audio_language: *b"eng",
            timing: Vec::new(),
            replace_sound: true,
        })?;
        self.event(
            tx,
            "Verifying",
            0.,
            "Verifying unchanged video and the English soundtrack",
        );
        let info = crate::media::probe(&output)?;
        let repaired = crate::media_pipeline::analysis::audio_track_digests(&output)?;
        if !repaired.iter().any(|digest| digest == &hash)
            || crate::media_pipeline::analysis::video_track_digest(&output)? != picture
            || proof["video_ms"]
                .as_u64()
                .is_none_or(|n| n.abs_diff(info.ticks as u64 / 10000) > 1000)
        {
            return Err("Audio repair verification failed".into());
        }
        proof["audio_hash"] = hash.into();
        proof["audio_ms"] = ms.into();
        proof["bytes"] = file_count(&output).into();
        proof["video_sha"] = picture.into();
        Ok(output)
    }

    fn restore_sound(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        d: &Drive,
        worker_slot: Option<(&Arc<JobScheduler>, &mut Option<JobPermit>)>,
    ) -> R<()> {
        let requests = sound_requests(d);
        let reader = reader_lock(d);
        let permit = crate::queue::lock_reader_for_job(&reader, &self.stop, worker_slot)
            .map_err(|err| {
                if err == "Drive worker interrupted" {
                    "Reader unavailable".into()
                } else {
                    err
                }
            })?;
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
            // The English track is taken out of the program the disc holds,
            // so its frames are carried across as they stand.
            let stream =
                crate::media_pipeline::ps::extract_audio_stream(&dir.join("feature.mpg"), 0x80)?;
            let frames = crate::media_pipeline::ac3::split_syncframes(&stream);
            if frames.frames.is_empty() {
                return Err("The DVD does not carry an English Dolby Digital track".into());
            }
            let mut english = Vec::new();
            for frame in &frames.frames {
                english.extend_from_slice(frame);
            }
            fs::write(dir.join("english.ac3"), &english).msg()?;
            let before = fs::metadata(src).msg()?;
            let output = self.sound_remux(tx, &dir, src, &mut proof, &idx)?;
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
