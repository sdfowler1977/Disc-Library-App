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
#[cfg(test)]
#[test]
#[ignore = "Requires isolated DISC_LIBRARY_DATA"]
fn background_worker_handoff_and_crash_recovery() {
    assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
    let mut j = Job::new(
        home().join("copy.mpg"),
        Some(Drive {
            key: "crash-test".into(),
            kind: "DVD".into(),
            ..Default::default()
        }),
    );
    j.phase = "Attention".into();
    j.persist().unwrap();
    let mut queue = vec![j.clone()];
    assert!(!abandoned_job(&j.id));
    let owner = j.own_job().unwrap();
    assert!(!abandoned_job(&j.id));
    j.trigger = "auto";
    crate::reliability::begin(&mut j, &Config::load(), false);
    assert!(queue[0].own_job().is_err());
    j.phase = "Converting".into();
    j.pct = 0.51;
    j.note = "Encoding".into();
    j.persist().unwrap();
    j.publish_status(true);
    assert!(sync_saved(&mut queue));
    assert!(queue[0].external);
    assert_eq!(queue[0].pct, 0.51);
    assert!(history()
        .iter()
        .any(|v| v.id == j.id && v.external && v.active()));
    queue[0].control(false, true).unwrap();
    assert!(j.signal("pause").exists());
    queue[0].control(false, false).unwrap();
    assert!(j.check().is_ok());
    queue[0].control(true, false).unwrap();
    assert_eq!(j.check().unwrap_err(), "Stopped by user");
    let old = fs::read(j.local().join("live.json")).unwrap();
    let stale = queue[0].clone();
    drop(owner);
    assert!(abandoned_job(&j.id));
    assert_eq!(
        crate::reliability::summary().unwrap()["issues"]["Interrupted"],
        1
    );
    fs::write(j.local().join("live.json"), old).unwrap();
    assert!(sync_saved(&mut queue));
    assert_eq!(queue[0].phase, "Stopped");
    let _next = j.own_job().unwrap();
    j.phase = "Stopped".into();
    crate::reliability::finish(&j);
    j.phase = "Converting".into();
    j.publish_status(true);
    assert!(stale.control(true, false).is_err());
    assert!(j.check().is_ok());
}

#[cfg(test)]
#[test]
fn job_notifications_ignore_nonterminal_queue_states_and_cancellation() {
    let _lock = crate::overrides::test_env_lock();
    let data = crate::overrides::TestDataDir::new("notification-queue");
    let mut job = Job::new(data.path.join("input.mpg"), None);
    for phase in [
        "Review",
        "Duplicate",
        "Bonus disc",
        "Stopped",
        "Converting",
        "Waiting",
    ] {
        job.phase = phase.into();
        job.notify_outcome();
    }
    assert_eq!(
        disc_library::job_notifications::history(&data.path, 0, 0).unwrap()["total"],
        0
    );
}
