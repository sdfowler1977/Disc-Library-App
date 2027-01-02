// Operating-system locks release on a crash. Other processes can observe
// the last progress sample, but cannot write to the same job concurrently.
struct JobOwner {
    _lock: File,
    dir: PathBuf,
    token: String,
}
impl Drop for JobOwner {
    fn drop(&mut self) {
        for name in [
            "live.json".into(),
            format!("{}.pause", self.token),
            format!("{}.stop", self.token),
        ] {
            let _ = fs::remove_file(self.dir.join(name));
        }
    }
}
impl Job {
    fn own_job(&mut self) -> R<JobOwner> {
        let dir = self.local();
        fs::create_dir_all(&dir).msg()?;
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("job.lock"))
            .msg()?;
        lock.try_lock()
            .map_err(|_| "Another process is working on this job.")?;
        let _ = fs::remove_file(dir.join("live.json"));
        self.worker = id();
        self.external = false;
        Ok(JobOwner {
            _lock: lock,
            dir,
            token: self.worker.clone(),
        })
    }
    fn signal(&self, action: &str) -> PathBuf {
        home().join("cache").join(&self.id).join(format!("{}.{action}", self.worker))
    }
    pub fn control(&self, stop: bool, pause: bool) -> R<()> {
        if self.external {
            let active = background_job(&self.local())
                .ok_or("The background job finished. Refresh the queue.")?;
            if self.worker != active.worker {
                return Err("The job has restarted. Refresh the queue.".into());
            }
            if stop {
                save(&self.signal("stop"), "1")?;
            } else if pause {
                save(&self.signal("pause"), "1")?;
            } else if self.signal("pause").exists() {
                fs::remove_file(self.signal("pause")).msg()?;
            }
        }
        if stop {
            self.stop.store(true, Ordering::Relaxed);
        }
        self.paused.store(pause, Ordering::Relaxed);
        Ok(())
    }
    fn publish_status(&self, force: bool) {
        if self.worker.is_empty() || !self.active() {
            return;
        }
        thread_local! {static LAST:std::cell::RefCell<Option<Instant>>=const{std::cell::RefCell::new(None)};}
        if !LAST.with(|v| {
            if !force
                && v.borrow()
                    .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
            {
                return false;
            }
            v.replace(Some(Instant::now()));
            true
        }) {
            return;
        }
        let v = serde_json::json!({"worker":self.worker,"name":self.title(),"phase":self.phase,"progress":self.pct,"note":self.note,"expected":self.expected});
        let _ = save(&self.local().join("live.json"), &v.to_string());
    }
}
pub(crate) fn abandoned_job(id: &str) -> bool {
    if id.is_empty() || !id.bytes().all(|c| c.is_ascii_digit() || c == b'-') {
        return false;
    }
    let path = home().join("cache").join(id).join("job.lock");
    // A missing owner file or a permissions error gives no evidence.
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .is_ok_and(|f| f.try_lock().is_ok())
}
fn background_job(dir: &Path) -> Option<Job> {
    let live = dir.join("live.json");
    if !live.is_file() {
        return None;
    }
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join("job.lock"))
        .ok()?;
    if !matches!(file.try_lock(), Err(std::fs::TryLockError::WouldBlock)) {
        return None;
    }
    let status = record(&live).ok()?;
    let mut j = read_job(dir)?;
    if j.phase == "Saved" {
        return None;
    }
    j.worker = status["worker"].as_str()?.to_string();
    if j.worker.is_empty() || !j.worker.bytes().all(|v| v.is_ascii_digit() || v == b'-') {
        return None;
    }
    j.name = status["name"].as_str()?.into();
    j.phase = status["phase"].as_str()?.into();
    if !j.active() {
        return None;
    }
    j.note = format!("Background · {}", status["note"].as_str()?);
    j.expected = status["expected"].as_u64()?;
    j.pct = status["progress"].as_f64()?.clamp(0., 1.) as f32;
    j.external = true;
    j.paused
        .store(j.signal("pause").exists(), Ordering::Relaxed);
    j.stop.store(j.signal("stop").exists(), Ordering::Relaxed);
    Some(j)
}

