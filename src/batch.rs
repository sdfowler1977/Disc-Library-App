// A single owner holds the drive for the entire disc. Each program gets
// a private cache, proof and publication receipt under that owner.
fn relocate_batch(parent: &Path, from: &Path, to: &Path) {
    if let Ok(list) = fs::read_dir(parent.join("programs")) {
        for child in list.flatten() {
            let p = child.path().join("job");
            if let Some(j) = saved_job(&child.path()).filter(|j| j.saved == from) {
                if let Ok(data) = fs::read_to_string(&p) {
                    let mut lines: Vec<String> = data.lines().map(str::to_owned).collect();
                    lines[4] = to.display().to_string();
                    if save(&p, &(lines.join("\n") + "\n")).is_err() {
                        eprintln!("Could not update {}", j.name)
                    }
                }
            }
        }
    }
}
fn prior_episode(s: &crate::library::Settings, v: &Record) -> Option<(u64, String)> {
    let disc = v["disc"].as_u64()?.checked_sub(1)?;
    let mut result = None;
    for d in fs::read_dir(home().join("cache")).ok()?.flatten() {
        let p = d.path();
        if !p.join("disc-plan.json").is_file() {
            continue;
        }
        let Ok(x) = record(&p.join("disc-plan.json")) else {
            continue;
        };
        if x["tv"] == true
            && x["disc"] == disc
            && x["season"] == v["season"]
            && (x["show"] == v["show"]
                || x["series_key"]
                    .as_str()
                    .is_some_and(|k| !k.is_empty() && v["series_key"] == k))
            && x["tvroot"] == serde_json::json!(s.tv)
            && saved_job(&p).is_some()
            && batch_complete(&p)
        {
            let num = x["outputs"].as_array()?.last()?["episode"].as_u64()? + 1;
            let next = (num, x["show"].as_str()?.to_owned());
            if result.as_ref().is_some_and(|x| x != &next) {
                return None;
            }
            result = Some(next)
        }
    }
    result
}
fn batch_complete(dir: &Path) -> bool {
    let Ok(v) = record(&dir.join("disc-plan.json")) else {
        return false;
    };
    v["outputs"].as_array().is_some_and(|a| {
        !a.is_empty()
            && a.iter().enumerate().all(|(i, item)| {
                program_saved(&dir.join("programs").join((i + 1).to_string()), item).is_some()
            })
    })
}
fn program_saved(dir: &Path, out: &Record) -> Option<Job> {
    let done = saved_job(dir)?;
    let proof = record(&dir.join("queen-proof.json")).ok()?;
    (done.name == out["name"]
        && proof["name"] == done.name
        && done.saved.is_file()
        && proof["bytes"]
            .as_u64()
            .is_some_and(|n| n > 0 && n == file_count(&done.saved)))
    .then_some(done)
}
/// Programs this disc already saved in an earlier job that still sit verified at
/// the same destination are adopted into the current job. Re-inserting a disc to
/// redo one title then resumes the remaining titles instead of stopping on the
/// existing title.
fn adopt_prior_programs(job: &Job, plan: &Record, outputs: &[Record]) {
    let Some(identity) = plan["identity"].as_str().filter(|v| !v.is_empty()) else {
        return;
    };
    let Ok(list) = fs::read_dir(home().join("cache")) else {
        return;
    };
    let mut priors: Vec<(PathBuf, Record)> = Vec::new();
    for entry in list.flatten() {
        let dir = entry.path();
        if dir == job.local() {
            continue;
        }
        let Ok(v) = record(&dir.join("disc-plan.json")) else {
            continue;
        };
        if v["identity"] == serde_json::json!(identity) {
            priors.push((dir, v));
        }
    }
    for (index, out) in outputs.iter().enumerate() {
        let dest = job.local().join("programs").join((index + 1).to_string());
        if program_saved(&dest, out).is_some() {
            continue;
        }
        let (Some(folder), Some(name)) = (out["dest"].as_str(), out["name"].as_str()) else {
            continue;
        };
        if !Path::new(folder)
            .join(format!("{name}.mp4"))
            .try_exists()
            .unwrap_or(false)
        {
            continue;
        }
        for (dir, v) in &priors {
            let Some(items) = v["outputs"].as_array() else {
                continue;
            };
            let Some((old_index, old)) = items.iter().enumerate().find(|(_, item)| {
                item["name"] == out["name"] && item["dest"] == out["dest"]
            }) else {
                continue;
            };
            let from = dir.join("programs").join((old_index + 1).to_string());
            if program_saved(&from, old).is_none() {
                continue;
            }
            if fs::create_dir_all(&dest).is_ok() {
                let mut copied = true;
                for file in ["job", "queen-proof.json"] {
                    copied &= fs::copy(from.join(file), dest.join(file)).is_ok();
                }
                if copied && program_saved(&dest, out).is_some() {
                    break;
                }
            }
        }
    }
}
impl Job {
    pub fn batch_file(&self) -> PathBuf {
        self.local().join("disc-plan.json")
    }
    pub fn pending_batch(&self) -> Option<Record> {
        record(&self.batch_file())
            .ok()
            .filter(|v| v["approved"] != true)
    }
    pub fn completed_here(&self, s: &crate::library::Settings) -> bool {
        if !self.batch_file().exists() {
            return self
                .saved
                .parent()
                .is_some_and(|d| d == s.movies || d.parent() == Some(&s.movies))
                && self.saved.is_file();
        }
        record(&self.batch_file()).is_ok_and(|v| {
            v["root"] == serde_json::json!(s.movies)
                && (v["tv"] != true || v["tvroot"] == serde_json::json!(s.tv))
        }) && batch_complete(&self.local())
    }
    pub fn approve_plan(&self, v: &mut Record, cfg: &Config) -> R<()> {
        if self.active()
            || self.phase == "Saved"
            || self.drive.as_ref().is_none_or(|d| v["identity"] != d.key)
        {
            return Err("Disc job changed".into());
        }
        let s = crate::library::Settings::load(Path::new(&cfg.dest));
        let outputs = crate::series::outputs(v, &s)?;
        adopt_prior_programs(self, v, &outputs);
        validate_programs(self, &outputs, v["tv"] == true)?;
        let mut next = v.clone();
        next["outputs"] = serde_json::json!(outputs);
        next["approved"] = true.into();
        next["root"] = serde_json::json!(s.movies);
        next["tvroot"] = serde_json::json!(s.tv);
        save(&self.batch_file(), &next.to_string())?;
        *v = next;
        Ok(())
    }
    fn batch_plan(&mut self, tx: &Sender<Job>, cfg: &Config, d: &Drive) -> R<Option<Record>> {
        let s = crate::library::Settings::load(Path::new(&cfg.dest));
        let file = self.batch_file();
        if file.try_exists().msg()? {
            let plan = record(&file)?;
            if plan["identity"] != d.key
                || plan["root"] != serde_json::json!(s.movies)
                || plan["tv"] == true && plan["tvroot"] != serde_json::json!(s.tv)
            {
                return Err(
                    "Restore the original disc and library location to resume this set.".into(),
                );
            }
            if plan["approved"] == true
                || plan["forced"] == true
                || plan["tv"] != true
                || s.review
                || self.local().join("programs").exists()
            {
                return Ok(Some(plan));
            }
            // On reinsertion or upgrade re-evaluate an untouched automatic TV review.
            // Never replace a user-approved plan or any started programs.
            let (all, unknown) = crate::playback::title_inventory(&d.root)?;
            if !crate::series::plan(&d.label, &all, unknown, false)
                .is_some_and(|x| x["confident"] == true && x["tv"] == true)
            {
                return Ok(Some(plan));
            }
        }
        self.event(
            tx,
            "Scanning",
            0.,
            "Checking for individual episodes and movies",
        );
        let (all, unknown) = match crate::playback::title_inventory(&d.root) {
            Ok(a) => a,
            Err(e) if s.review => return Err(e),
            Err(_) => return Ok(None),
        };
        self.check()?;
        let Some(mut plan) = crate::series::plan(&d.label, &all, unknown, s.review) else {
            return Ok(None);
        };
        if self.manual.load(Ordering::Relaxed) {
            return Ok(None);
        }
        plan["identity"] = d.key.clone().into();
        plan["root"] = serde_json::json!(s.movies);
        plan["tvroot"] = serde_json::json!(s.tv);
        if plan["first"] == "0" {
            if let Some((first, show)) = prior_episode(&s, &plan) {
                plan["show"] = show.into();
                plan["first"] = first.to_string().into()
            }
        }
        if plan["tv"] == true
            && s.ended(
                plan["show"].as_str().unwrap_or(""),
                crate::series::parse(&plan, "season")?,
            )
        {
            plan["confident"] = false.into();
            plan["ended"] = true.into();
        }
        let mut review_note: Option<String> = None;
        if plan["confident"] == true && !s.review {
            if let Ok(outputs) = crate::series::outputs(&plan, &s) {
                adopt_prior_programs(self, &plan, &outputs);
                match validate_programs(self, &outputs, plan["tv"] == true) {
                    Ok(()) => {
                        plan["approved"] = true.into();
                        plan["outputs"] = serde_json::json!(outputs);
                    }
                    Err(e) => {
                        crate::reliability::step(self, "disc_title_conflict", &e);
                        review_note = Some(e);
                    }
                }
            }
        }
        if plan["approved"] != true && plan["tv"] == false && !s.review && review_note.is_none() {
            self.event(
                tx,
                "Checking",
                0.,
                "The configured AI is checking movie names for review",
            );
            if let Err(e) = crate::series::suggest(&mut plan) {
                crate::reliability::step(self, "disc_names_pending", &e);
                review_note = Some(e);
            }
        }
        if let Some(note) = review_note {
            plan["review_note"] = note.into();
        }
        self.check()?;
        save(&file, &plan.to_string())?;
        Ok(Some(plan))
    }
    fn run_batch(&mut self, tx: &Sender<Job>, cfg: &Config, d: &Drive, plan: Record) -> R<()> {
        if plan["approved"] != true {
            let note = plan["review_note"]
                .as_str()
                .filter(|v| !v.is_empty())
                .unwrap_or("Open this disc to confirm programs, names and order.");
            self.event(tx, "Review", 0., note);
            return Ok(());
        }
        let s = crate::library::Settings::load(Path::new(&cfg.dest));
        let outputs = crate::series::outputs(&plan, &s)?;
        if plan["outputs"] != serde_json::json!(outputs) {
            return Err("Disc plan changed. Check the library settings.".into());
        }
        let tv = plan["tv"] == true;
        validate_programs(self, &outputs, tv)?;
        if tv {
            s.make_season(
                plan["show"].as_str().ok_or("Missing show")?,
                crate::series::parse(&plan, "season")?,
            )?;
        }
        let mut options = cfg.clone();
        options.eject = false;
        let mut failures = Vec::new();
        let mut workers: Vec<(String, thread::JoinHandle<Option<String>>)> = Vec::new();
        let sequential = sequential_mode();
        for (index, item) in outputs.iter().enumerate() {
            self.check()?;
            let mut child = self.clone();
            child.program = Some((index + 1, outputs.len()));
            if program_saved(&child.local(), item).is_some() {
                continue;
            }
            child.name = item["name"].as_str().ok_or("Invalid program")?.into();
            child.trigger = if tv { "episode" } else { "multi_movie" };
            child.manual = Arc::new(AtomicBool::new(false));
            child.saved = PathBuf::new();
            child.ready = PathBuf::new();
            options.dest = item["dest"].as_str().ok_or("Missing destination")?.into();
            child.event(tx, "Checking", 0., "Checking verified programs");
            child.persist()?;
            match child.queen_read_stage(tx, &options, Some(&item["selection"])) {
                Ok(Some((job_dir, encoded))) => {
                    if sequential {
                        let res = child.queen_finish_stage(tx, &options, &job_dir, encoded);
                        if res.is_err() || program_saved(&child.local(), item).is_none() {
                            self.check()?;
                            let e = res.err().unwrap_or_else(|| "No verified file".into());
                            crate::reliability::step(&child, "program_failed", &e);
                            child.phase = "Attention".into();
                            child.note = e.clone();
                            let _ = child.persist();
                            failures.push(format!("{} · {e}", child.name));
                            if !drives().contains(d) || temporary_destination(&e) || e.contains("space") {
                                break;
                            }
                        }
                    } else {
                        // Pipeline: optical drive is now free to read the next program while
                        // this program encodes, verifies, and saves in a bounded worker thread.
                        let tx_w = tx.clone();
                        let opts_w = options.clone();
                        let item_w = item.clone();
                        let name_w = child.name.clone();
                        let handle = thread::spawn(move || {
                            let res = child.queen_finish_stage(&tx_w, &opts_w, &job_dir, encoded);
                            if res.is_ok() && program_saved(&child.local(), &item_w).is_some() {
                                None
                            } else {
                                let e = res.err().unwrap_or_else(|| "No verified file".into());
                                crate::reliability::step(&child, "program_failed", &e);
                                child.phase = "Attention".into();
                                child.note = e.clone();
                                let _ = child.persist();
                                Some(format!("{} · {e}", child.name))
                            }
                        });
                        workers.push((name_w, handle));
                    }
                }
                Ok(None) => (),
                Err(e) => {
                    self.check()?;
                    crate::reliability::step(&child, "program_failed", &e);
                    child.phase = "Attention".into();
                    child.note = e.clone();
                    let _ = child.persist();
                    failures.push(format!("{} · {e}", child.name));
                    if !drives().contains(d) || temporary_destination(&e) || e.contains("space") {
                        break;
                    }
                }
            }
        }
        for (name_w, handle) in workers {
            match handle.join() {
                Ok(Some(err)) => failures.push(err),
                Ok(None) => (),
                Err(_) => failures.push(format!("{name_w} · Encoder worker panicked")),
            }
        }
        if let Some(first) = failures.first() {
            return Err(format!("{} program(s) need retry. {first}", failures.len()));
        }
        self.check()?;
        if !batch_complete(&self.local()) {
            return Err("Check the saved files before retrying this disc.".into());
        }
        let first = saved_job(&self.local().join("programs/1")).ok_or("Missing first receipt")?;
        self.saved = first.saved;
        if tv {
            self.name = format!(
                "{} · Season {:02}",
                plan["show"].as_str().unwrap_or("TV"),
                crate::series::parse(&plan, "season")?
            )
        }
        let mut note = format!(
            "{} {} verified and saved",
            outputs.len(),
            if tv { "episodes" } else { "movies" }
        );
        let mut receipt = self.clone();
        receipt.phase = "Saved".into();
        receipt.note = note.clone();
        receipt.persist()?;
        if cfg.eject {
            self.event(tx, "Saving", 1., "All programs verified · Ejecting disc");
            let result = release_disc(d);
            crate::reliability::step(self, result, "");
            if matches!(result, "eject_failed" | "eject_busy") {
                note.push_str(" · Check the tray")
            }
        }
        self.event(tx, "Saved", 1., &note);
        self.persist()
    }
}
fn validate_programs(job: &Job, outputs: &[Record], tv: bool) -> R<()> {
    for (i, out) in outputs.iter().enumerate() {
        let dir = job.local().join("programs").join((i + 1).to_string());
        if program_saved(&dir, out).is_some() {
            continue;
        }
        if saved_job(&dir).is_some() {
            return Err(
                "Previously verified file is missing or has changed. Restore it and retry.".into(),
            );
        }
        let p = Path::new(out["dest"].as_str().ok_or("Missing folder")?);
        let name = out["name"].as_str().ok_or("Missing name")?;
        if p.join(format!("{name}.mp4")).try_exists().msg()?
            || tv
                && crate::library::episode_exists(
                    p,
                    crate::series::n(out, "season"),
                    crate::series::n(out, "episode"),
                )?
        {
            return Err(format!(
                "Existing title preserved · {name}. Check numbering or deselect this title."
            ));
        }
    }
    Ok(())
}

impl Job {
    pub(crate) fn disc_programs(&self) -> R<Record> {
        let v = record(&self.batch_file())?;
        let mut items = v["items"].clone();
        for item in items.as_array_mut().ok_or("No programs")? {
            item.as_object_mut()
                .ok_or("Invalid program")?
                .remove("source");
        }
        let outputs: Vec<_> = v["outputs"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .map(|(i, out)| {
                let mut result = serde_json::json!({"name":out["name"],"index":i+1});
                if self.phase == "Saved"
                    && program_saved(
                        &self.local().join("programs").join((i + 1).to_string()),
                        out,
                    )
                    .is_some()
                {
                    result["output_id"] = format!("{}-p{}", self.id, i + 1).into()
                }
                result
            })
            .collect();
        Ok(
            serde_json::json!({"tv":v["tv"],"show":v["show"],"season":v["season"],"first":v["first"],"approved":v["approved"],"items":items,"outputs":outputs}),
        )
    }
    pub(crate) fn program_output(&self, index: usize) -> R<PathBuf> {
        let v = record(&self.batch_file())?;
        let out = &v["outputs"][index.checked_sub(1).ok_or("Programs start at 1")?];
        program_saved(&self.local().join("programs").join(index.to_string()), out)
            .map(|j| j.saved)
            .ok_or_else(|| "Missing verified output".into())
    }
    pub(crate) fn review_programs(&self, request: &str, cfg: &Config) -> R<()> {
        let mut v = self.pending_batch().ok_or("No pending program choices")?;
        let spec: Record = serde_json::from_str(request).map_err(|e| e.to_string())?;
        let choices = spec["items"].as_array().ok_or("Choose program numbers")?;
        let mut order = Vec::new();
        let mut available = v["items"].as_array().ok_or("Missing programs")?.clone();
        for c in choices {
            let pos = available
                .iter()
                .position(|r| r["title"] == c["title"])
                .ok_or("Choose distinct listed titles")?;
            let mut item = available.remove(pos);
            for key in ["name", "ranges"] {
                if let Some(text) = c[key].as_str() {
                    item[key] = text.into()
                }
            }
            item["enabled"] = true.into();
            order.push(item)
        }
        for item in &mut available {
            item["enabled"] = false.into()
        }
        order.extend(available);
        v["items"] = order.into();
        if let Some(tv) = spec["tv"].as_bool() {
            v["tv"] = tv.into()
        }
        for k in ["show", "season", "first"] {
            if let Some(text) = spec[k].as_str() {
                v[k] = text.into()
            } else if let Some(n) = spec[k].as_u64() {
                v[k] = n.to_string().into()
            }
        }
        self.approve_plan(&mut v, cfg)
    }
}
