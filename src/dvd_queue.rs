// The DVD route uses the same verified library delivery and persisted history as file jobs.
use serde_json::Value as Record;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::{
    process::{Child, Command, Stdio},
};
fn record(p: &Path) -> R<Record> {
    serde_json::from_slice(&fs::read(p).msg()?).map_err(|e| e.to_string())
}
fn dvd_child(cmd: &str, job: &Path, log: &str) -> R<Command> {
    let binary=std::env::current_exe().msg()?;
    let mut c = Command::new(binary);
    #[cfg(windows)]
    c.creation_flags(0x08000000);
    #[cfg(unix)]
    std::os::unix::process::CommandExt::process_group(&mut c,0);
    c.arg(cmd)
        .current_dir(job)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(File::create(job.join(log)).msg()?);
    Ok(c)
}
fn file_count(p: &Path) -> u64 {
    p.metadata().map(|m| m.len()).unwrap_or_default()
}
fn fraction(job: &Path, progress: &str, ms: u64) -> f32 {
    let n = fs::read_to_string(job.join(progress))
        .unwrap_or_default()
        .lines()
        .rev()
        .find_map(|l| l.strip_prefix("out_time_us="))
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    (n as f32 / 1000. / ms.max(1) as f32).clamp(0., 1.)
}
fn child_error(job: &Path, log: &str) -> String {
    fs::read_to_string(job.join(log))
        .unwrap_or_default()
        .lines()
        .last()
        .unwrap_or("DVD task failed")
        .chars()
        .take(220)
        .collect()
}
struct Tasks(Vec<Child>);
impl Drop for Tasks {
    fn drop(&mut self) {
        for c in &mut self.0 {
            if c.try_wait().ok().flatten().is_none() {
                disc_os_ffi::fs::kill_process_group(c.id());
                let _ = c.kill();
                let _ = c.wait();
            }
        }
    }
}
fn encoder_log(software: bool, timing: bool) -> &'static str {
    match (software, timing) {
        (false, false) => "process.log", (true, false) => "software.log",
        (false, true) => "timing.log", (true, true) => "timing-software.log",
    }
}
fn spawn_bound(cmd: &mut Command, pid_file: Option<&Path>) -> R<Child> {
    if let Some(path) = pid_file {
        if let Ok(text) = fs::read_to_string(path) {
            if let Ok(old_pid) = text.trim().parse::<u32>() {
                disc_os_ffi::fs::terminate_stale_worker_pid(old_pid);
            }
        }
    }
    let child = cmd.spawn().msg()?;
    disc_os_ffi::fs::bind_child_to_parent_job(child.id());
    if let Some(path) = pid_file {
        let _ = fs::write(path, format!("{}\n", child.id()));
    }
    Ok(child)
}

fn start_encoder(job: &Path, software: bool, timing: bool) -> R<Child> {
    // Preserve prior receipts until the reader has committed this title.
    crate::playback::complete_read(job)?;
    let pid_file = job.join("render.pid");
    if !timing && crate::planner::pending_audio_check(job) {
        let mut cmd=dvd_child("--queen-recheck-audio",job,encoder_log(software,timing))?;
        return spawn_bound(cmd.arg(job), Some(&pid_file));
    }
    for file in ["audio-check.json", "audio-check.txt", "audio-check.log", "audio-failure.txt",
                 "encoded.json", "verified.json", "convert.txt", "decode.txt", "timeline.checked", "encoder.txt", "concealment.json"] {
        let path = job.join(file);
        if path.exists() { fs::remove_file(path).msg()?; }
    }
    let verb = if timing { "--queen-recover-timing" } else { "--queen-render" };
    let mut cmd = dvd_child(verb, job, encoder_log(software, timing))?;
    if software { cmd.env("DISC_SOFTWARE", "1"); }
    spawn_bound(cmd.arg(job), Some(&pid_file))
}
fn timing_retry(error: &str) -> bool {
    error.starts_with("Title duration mismatch,") || error == "Frame cadence changed"
        || error.starts_with("Picture count mismatch:")
}
/// Clear an unusable cached encode so the retry renders from the source.
///
/// A legacy or interrupted render may leave an output that cannot be
/// rechecked. Removing its receipts, output and scratch parts makes the next
/// pass take the ordinary fresh-render path instead of trusting stale state.
fn clear_recheck_cache(job: &Path) -> R<()> {
    for name in [
        "encoded.json",
        "audio-check.json",
        "audio-check.txt",
        "audio-check.log",
        "encoded.mp4",
        "original.ac3",
        "convert.txt",
    ] {
        match fs::remove_file(job.join(name)) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Cannot clear the stale encode: {e}")),
        }
    }
    if let Ok(entries) = fs::read_dir(job) {
        for entry in entries.flatten() {
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with("encoded.mp4.part.")
            {
                match fs::remove_file(entry.path()) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => return Err(format!("Cannot clear the stale encode: {e}")),
                }
            }
        }
    }
    Ok(())
}

include!("automatic.rs");
#[cfg(test)]
#[test]
fn eject_checks_original_volume_and_waits_for_removal(){
    let d=Drive{root:"D:/".into(),key:"old".into(),label:"Movie".into(),kind:"DVD".into()};
    for mounted in [vec![],vec![Drive{key:"new".into(),..d.clone()}],vec![Drive{root:"E:/".into(),..d.clone()}]]{
        assert_eq!(eject_original(&d,||mounted.clone(),|_|panic!("wrong disc"),||{}),"eject_skipped");
    }
    let mut calls=0;
    let mut scans=0;
    let outcome=eject_original(&d,||{scans+=1;if scans<4{vec![d.clone()]}else{vec![]}},|v|{assert_eq!(v,&d);calls+=1;Ok(())},||{});
    assert_eq!((outcome,calls,scans),("ejected",1,4));
    assert_eq!(eject_original(&d,||vec![d.clone()],|_|Ok(()),||{}),"eject_failed");
    assert_eq!(eject_original(&d,||vec![d.clone()],|_|Err("busy".into()),||{}),"eject_failed");
}
pub(crate) fn auto_damage_recovery_enabled() -> bool {
    fs::read_to_string(home().join("studio.json"))
        .ok()
        .and_then(|raw| crate::settings_registry::SettingsRegistry::from_json(&raw).ok())
        .and_then(|r| r.get_bool("disc.auto_damage_recovery").ok())
        .unwrap_or(true)
}

fn retry_read(error: &str) -> bool {
    [
        "DVD read failed",
        "DVD read stalled",
        "Too many consecutive unreadable DVD sectors",
        "DVD reader skipped",
        "DVD stopped reading",
        "DVD playback reported a navigation error",
        "DVD playback did not reach every chapter",
        "DVD reader did not confirm",
        "Incomplete feature ",
        "Damaged DVD picture or sound",
    ]
    .iter()
    .any(|prefix| error.starts_with(prefix))
}

#[cfg(test)]
#[test]
fn retry_read_triggers_auto_recovery_for_stalls_and_bad_sectors() {
    assert!(retry_read(
        "DVD read stalled for 180s at 52.4% with no data (disc may be scratched)"
    ));
    assert!(retry_read(
        "Too many consecutive unreadable DVD sectors (264) at sector 1022961"
    ));
    assert!(retry_read("DVD read failed"));
    assert!(!retry_read("Cancelled by user"));
}

impl Job {
    /// Before a cached disc read is (re-)encoded, re-read any sector that came
    /// back damaged while the original disc is in the drive. Returns true when
    /// sectors were repaired, so stale results derived from the bad copy are
    /// discarded and the movie is encoded again from the corrected read.
    fn repair_cached_read(&mut self, tx: &Sender<Job>, drive: &Drive, job: &Path) -> bool {
        if !job.join("sectors.json").is_file() || !drives().contains(drive) {
            return false;
        }
        self.event(tx, "Checking", 0., "Checking the DVD read for damaged sectors");
        match crate::playback::repair_program_sectors(&drive.root, job, &drive.key) {
            Ok((0, 0)) => false,
            Ok((repaired, left)) => {
                crate::reliability::step(
                    self,
                    "sector_repair",
                    &format!("{repaired} damaged DVD sector(s) re-read cleanly, {left} still unreadable"),
                );
                if repaired > 0 {
                    for name in ["encoded.json", "encoded.mp4", "verified.json", "verified.mp4",
                                 "audio-check.json", "audio-failure.txt", "original.ac3", "source.sha",
                                 "timeline.checked", "concealment.json"] {
                        let _ = fs::remove_file(job.join(name));
                    }
                }
                repaired > 0
            }
            Err(e) => {
                crate::reliability::step(self, "sector_repair_failed", &e);
                false
            }
        }
    }
    #[cfg_attr(not(test), allow(dead_code))]
    fn queen_dvd(&mut self, tx: &Sender<Job>, cfg: &Config) -> R<()> {
        self.queen_program(tx, cfg, None, None)
    }
    fn queen_dvd_with_slot(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        worker_slot: Option<(&Arc<JobScheduler>, &mut Option<JobPermit>)>,
    ) -> R<()> {
        self.queen_program(tx, cfg, None, worker_slot)
    }
    fn queen_program(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        program_index: Option<&Record>,
        worker_slot: Option<(&Arc<JobScheduler>, &mut Option<JobPermit>)>,
    ) -> R<()> {
        cfg.validate()?;
        let drive = self
            .drive
            .clone()
            .filter(|d| d.kind == "DVD")
            .ok_or("The AI DVD mode requires a mounted movie DVD. Use Adaptive for a file.")?;
        self.name = clean(&self.name);
        if self.name.is_empty() && !self.manual.load(Ordering::Relaxed) {
            self.name = crate::queue::drive_title(&drive.root, &drive.label, &drive);
        }
        if self.name.is_empty() && self.manual.load(Ordering::Relaxed) {
            self.event(tx, "Review", 0., "Enter a movie name to continue");
            return Ok(());
        }
        if program_index.is_some()||self.manual.load(Ordering::Relaxed){self.check_destination(tx,cfg)?;}
        if program_index.is_none() && !self.manual.load(Ordering::Relaxed) && self.batch_file().is_file(){
            let plan=self.batch_plan(tx,cfg,&drive)?.ok_or("Missing disc plan")?;
            return self.run_batch(tx,cfg,&drive,plan)
        }
        if !self.manual.load(Ordering::Relaxed) {
            if let Some(dir)=check_pending_navigation(&self.local(),&drive) {
                self.event(tx,"Checking",0.,"Checking the final chapter and menu boundary");
                match crate::playback::close_menu_read(&dir) {
                    Ok(_) => crate::reliability::step(self,"menu_return_recovered",""),
                    Err(_) => {
                        // A partial menu transition is never a complete movie.
                        // Retain the original attempt and let Retry start a fresh read.
                        crate::reliability::step(self,"boundary_retry","DVD menu boundary could not be verified");
                        self.check()?;
                    }
                }
            }
            if program_index.is_none()&&matches!(recover_last_probe(&self.local(),&drive,cfg),Ok(Some(_))){
                crate::reliability::step(self,"terminal_probe_recovered","");
            }
            if let Some((job, mut encoded)) = self.reusable_dvd(cfg, &drive) {
                if program_index.is_none(){self.check_destination(tx,cfg)?;}
                let selected=record(&job.join("selection.json"))?;
                if let Some(index)=program_index{
                    crate::series::matching_index(index,&selected)?;
                }
                if self.repair_cached_read(tx, &drive, &job) {
                    encoded = false;
                }
                self.expected = selected["expected_ms"]
                    .as_u64().ok_or("Missing DVD duration")? / 1000;
                if !encoded {
                    self.event(tx, "Checking", 0., "Resuming from the complete local DVD read");
                    self.encode_or_salvage(tx, cfg, &job)?;
                }
                self.finish_queen(tx, cfg, &job)?;
                remove_saved_media(&job);
                return Ok(());
            }
        }
        self.event(tx, "Queued", 0., "Waiting for DVD drive");
        let reader = crate::queue::reader_lock(&drive);
        let permit = crate::queue::lock_reader_for_job(&reader, &self.stop, worker_slot)
            .map_err(|err| {
                if err == "Drive worker interrupted" {
                    "Reader interrupted".into()
                } else {
                    err
                }
            })?;
        self.check()?;
        let started = Instant::now();
        while !drives().contains(&drive) && started.elapsed() < Duration::from_secs(12) {
            self.check()?;
            self.event(tx, "Queued", 0., "Waiting for the original DVD to mount");
            thread::sleep(Duration::from_millis(500));
        }
        if !drives().contains(&drive) {
            return Err("Reinsert the original DVD".into());
        }
        if program_index.is_none()&&!self.manual.load(Ordering::Relaxed)&& !self.local().join("recovery").is_dir(){
            if let Some(plan)=self.batch_plan(tx,cfg,&drive)?{
                drop(permit);
                return self.run_batch(tx,cfg,&drive,plan)
            }
        }
        if self.name.is_empty(){
            self.event(tx,"Review",0.,"Enter a movie name to continue");return Ok(())
        }
        if program_index.is_none(){self.check_destination(tx,cfg)?;}
        let mut repeat = if let Some(v)=program_index{Some(v.clone())}else if !self.manual.load(Ordering::Relaxed) {
            failed_title(&self.local(),&drive)
        } else {None};
        let resume=if !self.manual.load(Ordering::Relaxed) && self.local().join("recovery").is_dir(){
            latest_rescue(&self.local(),&drive)
        }else{None};
        let mut retried_menu=false;
        let mut retried_program=false;
        let job = if let Some((dir,idx))=resume {
            self.queen_recovery(tx,cfg,&drive,&idx,&dir,"Previous DVD read incomplete")?
        } else {loop {
            self.check()?;
            let job = self.local().join(format!("play-{}", id()));
            if retried_menu && repeat.is_none(){
                fs::create_dir_all(&job).msg()?;
                save(&job.join("retry-menu"),"1")?;
            }
            match self.read_title(tx,cfg,&drive,&job,repeat.as_ref()) {
                Ok(()) => break job,
                Err(e) if retry_selection(e.trim_end_matches(" Choose DVD menu to select Play manually.").trim_end_matches('.'),
                    retried_menu || repeat.is_some(),self.manual.load(Ordering::Relaxed) || job.join("manual.open").exists(),
                    job.join("selection.json").exists()) && drives().contains(&drive) => {
                    self.check()?;
                    if program_index.is_none() && !job.join("selection.json").exists()
                        && !self.manual.load(Ordering::Relaxed) {
                        if let Some(mut plan)=crate::playback::fallback_plan(&drive){
                            let s=crate::library::Settings::load(Path::new(&cfg.dest));
                            plan["identity"]=drive.key.clone().into();
                            plan["root"]=serde_json::json!(s.movies);
                            plan["tvroot"]=serde_json::json!(s.tv);
                            if self.manual.load(Ordering::Relaxed){continue}
                            self.check()?;
                            save(&self.batch_file(),&plan.to_string())?;
                            crate::reliability::step(self,"program_review",&e);
                            drop(permit);
                            return self.run_batch(tx,cfg,&drive,plan);
                        }
                    }
                    retried_menu=true;
                    crate::reliability::step(self,"menu_retry",&e);
                    self.event(tx,"Selecting",0.,"Reopening DVD and checking the disc's default Play path");
                    thread::sleep(Duration::from_secs(2));
                    if !drives().contains(&drive){return Err("Disc changed before automatic retry".into())}
                }
                Err(e) if retry_read(&e)&&program_index.is_some()&&!retried_program&&drives().contains(&drive)=>{
                    self.check()?;retried_program=true;
                    if let Some(idx)=repeat.as_mut(){if idx["range_start"].is_null(){idx["retry_navigation"]=true.into();}}
                    crate::reliability::step(self,"read_retry",&e);
                    self.event(tx,"Selecting",0.,"Retrying this DVD program");
                    save(&job.join("read-failure.txt"),&e)?;
                }
                Err(e) if retry_read(&e) && repeat.is_none() && drives().contains(&drive) => {
                    let selection = match record(&job.join("selection.json")) {
                        Ok(v) if v["identity"] == drive.key => v,
                        _ => return Err(e),
                    };
                    self.check()?;
                    save(&job.join("read-failure.txt"), &e)?;
                    // When a read already captured substantial verified footage
                    // (>= 50 MB) and then stalled or hit an unreadable scratch,
                    // jump straight into chapter recovery + AI gap repair
                    // instead of wasting 20 minutes re-reading Layer 0 from 0%.
                    let physical_scratch = e.starts_with("DVD read stalled")
                        || e.starts_with("Too many consecutive unreadable DVD sectors");
                    if physical_scratch
                        && selection["range_start"].is_null()
                        && file_count(&job.join("feature.mpg")) >= 50_000_000
                    {
                        if !auto_damage_recovery_enabled() {
                            return Err(format!(
                                "Physical damage detected on this DVD ({e}). Automatic damage repair is off in Settings — clean the disc or turn on 'Auto-repair damaged DVDs' to recover readable chapters."
                            ));
                        }
                        crate::reliability::step(self, "scratch_direct_recovery", &e);
                        self.event(
                            tx,
                            "Recovering",
                            0.,
                            "Damage detected on DVD · Repairing & recovering readable chapters (takes extra time; do not rush)",
                        );
                        break self.queen_recovery(tx, cfg, &drive, &selection, &job, &e)?;
                    }
                    crate::reliability::step(self,"read_retry",&e);
                    // Keep the first readable prefix until another path succeeds.
                    let mut retry=selection;
                    if retry["batch"]==true { retry["retry_navigation"]=true.into(); }
                    repeat = Some(retry);
                    self.event(tx, "Selecting", 0., "Read error. Retrying the same DVD title once.");
                    thread::sleep(Duration::from_secs(2));
                }
                Err(e) if retry_read(&e) && drives().contains(&drive) => {
                    let idx=record(&job.join("selection.json"))?;
                    if idx["identity"]!=drive.key{return Err(e)}
                    save(&job.join("read-failure.txt"),&e)?;
                    if !idx["range_start"].is_null(){return Err(e)}
                    if !auto_damage_recovery_enabled() {
                        return Err(format!(
                            "Physical damage detected on this DVD ({e}). Automatic damage repair is off in Settings — clean the disc or turn on 'Auto-repair damaged DVDs' to recover readable chapters."
                        ));
                    }
                    self.event(
                        tx,
                        "Recovering",
                        0.,
                        "Damage detected on DVD · Repairing & recovering readable chapters (takes extra time; do not rush)",
                    );
                    break self.queen_recovery(tx,cfg,&drive,&idx,&job,&e)?;
                }
                Err(e) => return Err(e),
            }
        }};
        drop(permit);
        if self.phase == "Saved" {
            return Ok(());
        }
        self.queen_finish_stage(tx, cfg, &job, false)
    }
    fn queen_read_stage(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        program_index: Option<&Record>,
    ) -> R<Option<(PathBuf, bool)>> {
        let drive = self.drive.clone().ok_or("Missing DVD drive")?;
        if !self.manual.load(Ordering::Relaxed) {
            if program_index.is_none() && matches!(recover_last_probe(&self.local(), &drive, cfg), Ok(Some(_))) {
                crate::reliability::step(self, "terminal_probe_recovered", "");
            }
            if let Some((job, mut encoded)) = self.reusable_dvd(cfg, &drive) {
                if program_index.is_none() { self.check_destination(tx, cfg)?; }
                let selected = record(&job.join("selection.json"))?;
                if let Some(index) = program_index {
                    crate::series::matching_index(index, &selected)?;
                }
                if self.repair_cached_read(tx, &drive, &job) {
                    encoded = false;
                }
                self.expected = selected["expected_ms"]
                    .as_u64().ok_or("Missing DVD duration")? / 1000;
                return Ok(Some((job, encoded)));
            }
        }
        self.event(tx, "Queued", 0., "Waiting for DVD drive");
        let reader = crate::queue::reader_lock(&drive);
        let permit = crate::queue::lock_reader(&reader, &self.stop)
            .map_err(|_| "Reader interrupted")?;
        self.check()?;
        let started = Instant::now();
        while !drives().contains(&drive) && started.elapsed() < Duration::from_secs(12) {
            self.check()?;
            self.event(tx, "Queued", 0., "Waiting for the original DVD to mount");
            thread::sleep(Duration::from_millis(500));
        }
        if !drives().contains(&drive) {
            return Err("Reinsert the original DVD".into());
        }
        if self.name.is_empty() && !self.manual.load(Ordering::Relaxed) {
            self.name = crate::queue::drive_title(&drive.root, &drive.label, &drive);
        }
        if self.name.is_empty() {
            self.event(tx, "Review", 0., "Enter a movie name to continue");
            return Ok(None);
        }
        if program_index.is_none() { self.check_destination(tx, cfg)?; }
        let mut repeat = program_index.cloned();
        let mut retried_program = false;
        let job = loop {
            self.check()?;
            let job = self.local().join(format!("play-{}", id()));
            match self.read_title(tx, cfg, &drive, &job, repeat.as_ref()) {
                Ok(()) => break job,
                Err(e) if retry_read(&e) && program_index.is_some() && !retried_program && drives().contains(&drive) => {
                    self.check()?;
                    retried_program = true;
                    if let Some(idx) = repeat.as_mut() {
                        if idx["range_start"].is_null() { idx["retry_navigation"] = true.into(); }
                    }
                    crate::reliability::step(self, "read_retry", &e);
                    self.event(tx, "Selecting", 0., "Retrying this DVD program");
                    save(&job.join("read-failure.txt"), &e)?;
                }
                Err(e) => return Err(e),
            }
        };
        drop(permit);
        Ok(Some((job, false)))
    }
    fn queen_finish_stage(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        job: &Path,
        encoded: bool,
    ) -> R<()> {
        let _encode_permit = EncodePermit::acquire();
        self.check()?;
        if !encoded {
            self.encode_or_salvage(tx, cfg, job)?;
        }
        self.finish_queen(tx, cfg, job)?;
        remove_saved_media(job);
        Ok(())
    }

    fn read_title(&mut self, tx: &Sender<Job>, cfg: &Config, drive: &Drive,
                       job: &Path, repeat: Option<&Record>) -> R<()> {
        fs::create_dir_all(&job).msg()?;
        reserve(&job, 19_000_000_000)?;
        save(
            &job.join("quality.txt"),
            &format!(
                "{} {} {}",
                cfg.quality.rate(),
                cfg.quality.texture(),
                cfg.height
            ),
        )?;
        if let Some(selection) = repeat {
            let planned=self.program.is_some() && selection["retry_navigation"]!=true;
            crate::reliability::step(self,if planned{"program_selection"}else{"reuse_selection"},"");
            save(&job.join("repeat.json"), &selection.to_string())?;
        }
        let request=job.join("manual.request");
        if repeat.is_none() && self.manual.load(Ordering::Relaxed){save(&request,"1")?;}
        let mut tasks = Tasks(vec![]);
        let mut capture = dvd_child("--dvd-play", &job, "navigation.log")?;
        capture.arg(&drive.root).arg(&job);
        tasks.0.push(spawn_bound(&mut capture, Some(&job.join("dvd-read.pid")))?);
        let mut last_read = (0, Instant::now());
        let mut sectors = 0;
        let mut menu_logged=false;
        let mut aspect = "";
        loop {
            self.check()?;
            if !menu_logged && job.join("manual.open").exists() {
                menu_logged=true;
                let requested=self.manual.load(Ordering::Relaxed);
                crate::reliability::step(self,"manual_menu",if requested {""} else {"Automatic menu did not select a title"});
            }
            if sectors == 0 && job.join("selection.json").is_file() {
                if let Ok(x) = record(&job.join("selection.json")) {
                    // A takeover click may arrive while the child commits the
                    // auto-selected title. Never publish that title as manual.
                    if repeat.is_none() && self.manual.load(Ordering::Relaxed) && x["manual_menu"]!=true {
                        return Err("Automatic Play had just finished. Choose DVD menu again to select a title.".into());
                    }
                    if x["identity"] != drive.key {
                        return Err("Disc changed during Play".into());
                    }
                    self.expected = x["expected_ms"].as_u64().ok_or("Missing duration")? / 1000;
                    sectors = x["sectors"].as_u64().ok_or("Missing size")?;
                    // Time spent choosing the feature isn't time waiting for data.
                    last_read = (0, Instant::now());
                    crate::reliability::selection(self,&x,repeat.is_some());
                    aspect = if x["wide"] == true {
                        "16:9 widescreen"
                    } else {
                        "Original 4:3"
                    };
                    let need = sectors * 2048
                        + self.expected
                            * (cfg.quality.kbps(cfg.height, true) as u64 * 280 + 300_000);
                    reserve(
                        &job,
                        need.saturating_sub(file_count(&job.join("feature.mpg"))),
                    )?;
                }
            }
            let n = file_count(&job.join("feature.mpg")).max(file_count(&job.join("program.tmp")));
            if n != last_read.0 { last_read = (n, Instant::now()); }
            let stalled_secs = last_read.1.elapsed().as_secs();
            // Never let a wedged USB optical drive stall Reading indefinitely with idle CPU/NPU/GPU.
            const DVD_READ_STALL_TIMEOUT_SECS: u64 = 180;
            if sectors > 0 && stalled_secs >= DVD_READ_STALL_TIMEOUT_SECS {
                let pct = ((n as f64 / (sectors.max(1) as f64 * 2048.0)) * 100.0).min(99.9);
                let msg = format!(
                    "DVD read stalled for {stalled_secs}s at {pct:.1}% with no data (disc may be scratched or drive stopped responding). Clean the disc and retry."
                );
                let _ = save(&job.join("read-failure.txt"), &msg);
                disc_os_ffi::fs::kill_process_group(tasks.0[0].id());
                let _ = tasks.0[0].kill();
                let _ = tasks.0[0].wait();
                return Err(msg);
            }
            let note = if sectors == 0 {
                if repeat.is_some() {
                    "Opening the selected DVD program".to_owned()
                } else if job.join("manual.open").exists() {
                    fs::read_to_string(job.join("preview.txt")).ok()
                        .filter(|v|!v.is_empty())
                        .unwrap_or_else(||"DVD preview · Choose Play, then Start copy".to_owned())
                } else if self.manual.load(Ordering::Relaxed) {
                    if !request.exists(){ save(&request, "1")?; }
                    "Opening manual DVD controls".to_owned()
                } else { format!("Checking main feature and Play · {}s", stalled_secs) }
            } else {
                if stalled_secs >= 12 {
                    if n==0 && job.join("navigation.read").is_file(){
                        format!("Opening DVD playback · {}s", stalled_secs)
                    } else {format!("Waiting for DVD data for {}s (timeout {}s)", stalled_secs, DVD_READ_STALL_TIMEOUT_SECS)}
                } else { format!("{aspect}  ·  Reading DVD before encoding") }
            };
            self.event(
                tx,
                if sectors > 0 {"Reading"} else if menu_logged {"DVD menu"} else {"Selecting"},
                (n as f32 / (sectors.max(1) as f32 * 2048.)).min(0.99),
                &note,
            );
            if let Some(status) = tasks.0[0].try_wait().msg()? {
                if !status.success() {
                    let err=child_error(&job, "navigation.log");
                    if crate::playback::menu_needs_help(&err) && repeat.is_none() && sectors==0 && !self.manual.load(Ordering::Relaxed) && !job.join("manual.open").exists(){
                        return Err(format!("{}. Choose DVD menu to select Play manually.",err.trim_end_matches('.')));
                    }
                    return Err(err);
                }
                break;
            }
            thread::sleep(Duration::from_millis(750))
        }
        crate::playback::complete_read(&job)?;
        if job.join("menu-end.json").is_file() {
            crate::reliability::step(self,"menu_return_confirmed","");
        }
        crate::reliability::step(self,"read_complete","");
        // Picture/field-clock chapters from the decrypted feature.mpg the read
        // stage just wrote. On any failure the existing 0.4.41 chapter path in
        // the planner writes chapters.ffmeta as before.
        match crate::picture_clock::write_job_picture_clock_chapters(&job) {
            Ok(()) => crate::reliability::step(self, "picture_clock_chapters", ""),
            Err(e) => crate::reliability::step(self, "picture_clock_chapters_fallback", &e),
        }
        let selection = record(&job.join("selection.json"))?;
        if selection["identity"] != drive.key { return Err("Disc changed during Play".into()); }
        self.expected = selection["expected_ms"].as_u64().ok_or("Missing duration")? / 1000;
        Ok(())
    }
    fn encode_or_salvage(&mut self,tx:&Sender<Job>,cfg:&Config,job:&Path)->R<()>{
        match self.encode_read(tx,cfg,job,false){
            Err(e) if crate::planner::damaged_source(job) || e.starts_with("Damaged DVD picture") => {
                self.check()?;
                let selection=record(&job.join("selection.json"))?;
                crate::reliability::step(self,"decode_salvage",&e);
                self.salvage(tx,&job.join("feature.mpg"),&e,crate::playback::reader_audio(&selection))
            }
            result=>result
        }
    }
    fn encode_read(&mut self, tx: &Sender<Job>, cfg: &Config, job: &Path, mut timing: bool) -> R<()> {
        let mut software = !cfg.hw || crate::overrides::resolve_force_software(&cfg.extra).value;
        loop {
            self.check()?;
            let log = encoder_log(software, timing);
            self.event(tx,"Checking",0.,"Read complete · Checking chapters and picture timing");
            let recheck=!timing && crate::planner::pending_audio_check(job);
            if recheck {crate::reliability::step(self,"audio_recheck","");}
            let mut task=Tasks(vec![start_encoder(job,software,timing)?]);
            let mut encoding=false;
            loop {
                self.check()?;
                if let Some(status) = task.0[0].try_wait().msg()? {
                    if status.success() { return Ok(()); }
                    let error = child_error(job, log);
                    if recheck && !crate::planner::damaged_source(job) {
                        crate::reliability::step(self,"cached_encode_retry",&error);
                        // A stale or incomplete cache may never skip the fresh render.
                        clear_recheck_cache(job)?;
                    } else if !timing && timing_retry(&error) && !crate::planner::damaged_source(job) {
                        crate::reliability::step(self,"timing_retry",&error);
                        timing = true;
                    } else if !software && job.join("queen.json").is_file() && encoder_retry(&error) {
                        crate::reliability::step(self,"software_retry",&error);
                        software = true;
                    } else { return Err(error); }
                    task.0.clear();
                    break;
                }
                if recheck || job.join("audio-check.txt").is_file() {
                    self.event(tx,"Checking",fraction(job,"audio-check.txt",self.expected*1000),"Checking the selected Dolby track and finished encode");
                } else if job.join("convert.txt").exists() {
                    if !encoding {
                        crate::reliability::step(self,"encode_after_read","");
                        encoding=true;
                    }
                    let note = if timing { "Encoding from the verified DVD timeline" }
                        else if software { "Software encoding with the AI restoration settings" }
                        else { "Applying the AI restoration plan" };
                    let encoder=fs::read_to_string(job.join("encoder.txt")).unwrap_or_default();
                    let label=if encoder.is_empty(){note.to_string()}else{format!("{encoder} · {note}")};
                    self.event(tx, "Converting", fraction(job,"convert.txt",self.expected*1000), &label);
                } else if job.join("timeline.checked").exists() {
                    self.event(tx, "Checking", 0., "Timing checked · Preparing AI restoration settings");
                }
                thread::sleep(Duration::from_secs(1));
            }
        }
    }

    // Only resume the latest selected title for this job. Never fall back to
    // an older edition after a different selection or a failed physical read.
    fn reusable_dvd(&self, cfg: &Config, drive: &Drive) -> Option<(PathBuf, bool)> {
        let job = fs::read_dir(self.local()).ok()?.flatten().filter(|e| {
            e.file_name().to_string_lossy().starts_with("play-")
                && e.file_type().is_ok_and(|t| t.is_dir())
        }).max_by_key(|e| e.file_name())?.path();
        let idx = record(&job.join("selection.json")).ok()?;
        if idx["identity"] != drive.key || drive.key.is_empty()
            || crate::quality::Quality::from_job(&job).ok()? != (cfg.quality, cfg.height)
            || crate::planner::damaged_source(&job) { return None; }
        if idx["tracks"].as_array().is_some_and(|t|t.len()>1) && idx["reader_audio"]!=128 && idx["multi_audio"]!=true && !job.join("sectors.json").exists(){return None}
        let bytes = crate::playback::complete_read(&job).ok()?;
        crate::playback::ensure_owned_navigation_log(&drive.root, &job).ok()?;
        let encoded = record(&job.join("encoded.json")).is_ok_and(|report| {
            report["source_bytes"] == bytes && report["selection"] == idx
                && file_count(&job.join("encoded.mp4")) > 0
                && file_count(&job.join("original.ac3")) > 0
                && job.join("queen.json").is_file()
        });
        Some((job, encoded))
    }
    #[cfg(test)]
    fn cached_queen(&self, cfg: &Config, drive: &Drive) -> Option<PathBuf> {
        self.reusable_dvd(cfg, drive).and_then(|(job, encoded)| encoded.then_some(job))
    }
    fn finish_queen(&mut self, tx: &Sender<Job>, cfg: &Config, job: &Path) -> R<()> {
        match self.verify_and_save(tx, cfg, job) {
            Err(e) if timing_retry(&e) && !job.join("timing.log").exists()
                && !job.join("timing-software.log").exists() && !crate::planner::damaged_source(job) => {
                crate::playback::complete_read(job)?;
                self.event(tx, "Checking", 0., "Rechecking all DVD picture timestamps");
                crate::reliability::step(self,"timing_retry",&e);
                self.encode_read(tx, cfg, job, true)?;
                self.verify_and_save(tx, cfg, job)
            }
            other => other,
        }?;
        // One completion path for fresh reads, desktop retries, timing
        // recovery and --resume-queen. A tray fault cannot undo a save.
        if self.phase=="Saved" {
            self.clean_recovery();
        }
        Ok(())
    }
    fn verify_and_save(&mut self, tx: &Sender<Job>, cfg: &Config, job: &Path) -> R<()> {
        self.check()?;
        self.check_destination(tx,cfg)?;
        let receipt = record(&job.join("encoded.json"))?;
        self.expected = receipt["video_ms"]
            .as_u64()
            .ok_or("Missing movie duration")?
            / 1000;
        self.event(
            tx,
            "Verifying",
            0.,
            "Checking source frames, chapter boundaries and audio",
        );
        if job.join("decode.txt").exists() { fs::remove_file(job.join("decode.txt")).msg()?; }
        let mut verify_cmd = dvd_child("--queen-verify", job, "verify.log")?;
        verify_cmd.arg(job).arg(&self.name);
        let mut tasks = Tasks(vec![spawn_bound(&mut verify_cmd, Some(&job.join("verify.pid")))?]);
        loop {
            self.check()?;
            if let Some(x) = tasks.0[0].try_wait().msg()? {
                if !x.success() {
                    return Err(child_error(job, "verify.log"));
                }
                break;
            }
            let f = fraction(job, "decode.txt", self.expected * 1000);
            if f > 0. {
                self.event(
                    tx,
                    "Verifying",
                    f,
                    "Decoding every frame and both soundtracks",
                )
            }
            thread::sleep(Duration::from_secs(2));
        }
        let proof = record(&job.join("verified.json"))?;
        let source = job.join("verified.mp4");
        if proof["name"] != self.name
            || proof["bytes"] != file_count(&source)
            || proof["frames"] != receipt["frames"]
        {
            return Err("Unverified DVD result".into());
        }
        fs::create_dir_all(self.local()).msg()?;
        save(&self.local().join("queen-proof.json"), &proof.to_string())?;
        self.deliver(
            tx,
            cfg,
            &source,
            &format!(
                "{}  ·  {}p  ·  AI restoration  ·  Stereo + original Dolby",
                if receipt["selection"]["wide"] == true {
                    "16:9"
                } else {
                    "4:3"
                },
                crate::quality::Quality::from_job(job)?.1
            ),
        )
    }
}
fn check_pending_navigation(dir:&Path,drive:&Drive)->Option<PathBuf>{
    let play=fs::read_dir(dir).ok()?.flatten().filter(|e|e.file_name().to_string_lossy().starts_with("play-")
        && e.file_type().is_ok_and(|t|t.is_dir())).max_by_key(|e|e.file_name())?.path();
    if play.join("complete").exists() || !play.join("navigation.read").is_file() || !play.join("feature.mpg").is_file(){return None}
    let idx=record(&play.join("selection.json")).ok()?;
    if drive.key.is_empty() || idx["identity"]!=drive.key || idx["navigation"]!=true {return None}
    let log=fs::read_to_string(play.join("reader.log")).ok()?;
    if !log.contains(" - domain=8") && !log.contains(" - domain=4") {
        if log.contains("main debug: EOF reached") && !crate::planner::damaged_source(&play) {
            let _=crate::playback::recover_terminal(&play,&idx);
        }
        return None
    }
    Some(play)
}
fn remove_saved_media(job: &Path) {
    for name in ["episode.m2v","feature.mpg", "encoded.mp4", "original.ac3", "verified.mp4","menu-tail.bin","program.ac3","program-raw.ac3","program-prefix.mpg","program-suffix.mpg"] {
        let _ = fs::remove_file(job.join(name));
    }
}
pub fn resume_queen(id: &str, title: &str) -> R<String> {
    let mut job = history()
        .into_iter()
        .find(|x| x.id == id && matches!(x.phase.as_str(), "Attention" | "Needs selection" | "Stopped"))
        .ok_or("Choose a stopped DVD job")?;
    let cfg = Config::load();
    cfg.validate()?;
    job.name=clean(title);
    if job.name.is_empty(){return Err("Enter a movie name".into())}
    preflight(&cfg,&job.name)?;
    let _owner=job.own_job()?;
    if saved_job(&job.local()).is_some(){return Err("Job already saved".into())}
    job.trigger="retry";
    job.phase="Checking".into();
    job.note="Checking the local DVD copy".into();
    job.persist()?;
    job.publish_status(true);
    crate::reliability::begin(&mut job,&cfg,true);
    let result=resume_from_cache(&mut job,&cfg);
    if let Err(note)=&result{
        let phase=if note=="Stopped by user"{"Stopped"}else{"Attention"};
        crate::reliability::phase(&job,phase,note);
        job.phase=phase.into();
        job.note=note.clone();
        let _=job.persist();
    }
    crate::reliability::finish(&job);
    drop(_owner);
    job.notify_outcome();
    result
}
fn resume_from_cache(job:&mut Job,cfg:&Config)->R<String>{
    let drive = job
        .drive
        .as_ref()
        .filter(|d| d.kind == "DVD")
        .ok_or("Missing DVD identity")?;
    if let Some(dir)=check_pending_navigation(&job.local(),drive) {
        crate::playback::close_menu_read(&dir)?;
        crate::reliability::step(job,"menu_return_recovered","");
    }
    if matches!(recover_last_probe(&job.local(),drive,cfg),Ok(Some(_))){
        crate::reliability::step(job,"terminal_probe_recovered","");
    }
    let (cached, encoded) = job.reusable_dvd(cfg, drive)
        .ok_or("No complete matching DVD read")?;
    let (tx, _rx) = std::sync::mpsc::channel();
    if !encoded {
        job.expected = record(&cached.join("selection.json"))?["expected_ms"]
            .as_u64().ok_or("Missing DVD duration")? / 1000;
        job.encode_or_salvage(&tx, &cfg, &cached)?;
    }
    job.finish_queen(&tx, &cfg, &cached)?;
    remove_saved_media(&cached);
    Ok(job.saved.display().to_string())
}
fn encoder_retry(error: &str) -> bool {
    error == "Encoder did not complete"
        || error == "Encoder exited early"
        || error.contains("os error 32")
        || error.contains("os error 109")
        || error.contains("os error 232")
}
// Earlier builds replaced the read failure with the reason a retry stopped.
// Show the last actual read for this disc, without rewriting saved records.
fn latest_rescue(dir:&Path,drive:&Drive)->Option<(PathBuf,Record)>{
    let play=fs::read_dir(dir).ok()?.flatten().filter(|e|e.file_name().to_string_lossy().starts_with("play-")
        && e.file_type().is_ok_and(|t|t.is_dir())).max_by_key(|e|e.file_name())?.path();
    let idx=record(&play.join("selection.json")).ok()?;
    if drive.key.is_empty() || idx["identity"]!=drive.key || play.join("complete").exists() || !play.join("read-failure.txt").is_file(){return None}
    Some((play,idx))
}
fn failed_title(dir:&Path,drive:&Drive)->Option<Record>{
    let play=fs::read_dir(dir).ok()?.flatten().filter(|e|e.file_name().to_string_lossy().starts_with("play-")
        && e.file_type().is_ok_and(|t|t.is_dir())).max_by_key(|e|e.file_name())?.path();
    let idx=record(&play.join("selection.json")).ok()?;
    if drive.key.is_empty() || idx["identity"]!=drive.key || play.join("complete").exists(){return None}
    let err=child_error(&play,"navigation.log");
    if retry_read(&err) || err.starts_with("DVD playback") {Some(idx)}else{None}
}
fn last_read_problem(dir: &Path, drive: &Drive) -> Option<String> {
    let play = fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| {
            e.file_name().to_string_lossy().starts_with("play-")
                && e.file_type().is_ok_and(|f| f.is_dir())
                && e.path().join("reader.log").is_file()
        })
        .max_by_key(|e| e.file_name())?
        .path();
    if record(&play.join("selection.json")).ok()?["identity"] != drive.key {
        return None;
    }
    if let Err(reason) = crate::playback::check_reader(&play) {
        if reason.starts_with("DVD read failed") || reason.starts_with("DVD reader skipped") {
            return Some(reason);
        }
    }
    crate::planner::damaged_source(&play)
        .then(|| "Damaged DVD picture or sound. Clean the disc and retry.".into())
}
#[cfg(test)]
#[test]
#[ignore = "Requires isolated DISC_LIBRARY_DATA"]
fn retry_requires_complete_matching_encode() {
    assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
    let mut cfg = Config::load();
    cfg.height = 1080;
    cfg.quality = crate::quality::Quality::parse("maximum", "balanced").unwrap();
    let drive = Drive {
        key: "disc-A".into(),
        kind: "DVD".into(),
        ..Default::default()
    };
    let j = Job::new(PathBuf::from("D:\\"), Some(drive.clone()));
    let p = j.local().join("play-1");
    fs::create_dir_all(&p).unwrap();
    for (name, text) in [
        ("quality.txt", "maximum balanced 1080"),
        ("reader.log", "main debug: EOF reached"),
        ("feature.mpg", "abc"),
        ("encoded.mp4", "video"),
        ("original.ac3", "audio"),
        ("complete", "3"),
        ("selection.json", r#"{"identity":"disc-A"}"#),
        ("queen.json", "{}"),
        (
            "encoded.json",
            r#"{"source_bytes":3,"selection":{"identity":"disc-A"}}"#,
        ),
    ] {
        fs::write(p.join(name), text).unwrap();
    }
    assert_eq!(j.cached_queen(&cfg, &drive).as_ref(), Some(&p));
    assert!(j
        .cached_queen(
            &cfg,
            &Drive {
                key: "disc-B".into(),
                ..drive.clone()
            }
        )
        .is_none());
    cfg.height = 2160;
    assert!(j.cached_queen(&cfg, &drive).is_none());
    cfg.height = 1080;
    fs::remove_file(p.join("encoded.json")).unwrap();
    assert_eq!(j.reusable_dvd(&cfg, &drive), Some((p.clone(), false)));
    assert!(j.cached_queen(&cfg, &drive).is_none());
    fs::write(p.join("selection.json"), r#"{"identity":"disc-A","tracks":[{"lang":25966},{"lang":26226}]}"#).unwrap();
    assert!(j.reusable_dvd(&cfg,&drive).is_none());
    fs::write(p.join("selection.json"), r#"{"identity":"disc-A"}"#).unwrap();
    fs::write(p.join("encode.log"), "mpeg2video: damaged").unwrap();
    assert!(j.reusable_dvd(&cfg, &drive).is_none());
    fs::write(p.join("encode.log"), "").unwrap();
    fs::write(p.join("complete"), "4").unwrap();
    assert!(j.reusable_dvd(&cfg, &drive).is_none());
    assert!(j.cached_queen(&cfg, &drive).is_none());
    fs::write(p.join("complete"), "3").unwrap();
    fs::write(p.join("reader.log"), "dvdread error: read failed").unwrap();
    assert!(j.reusable_dvd(&cfg, &drive).is_none());
    assert!(j.cached_queen(&cfg, &drive).is_none());
    fs::remove_dir_all(j.local()).unwrap();
}
#[cfg(test)]
#[test]
fn sequential_encode_requires_a_committed_read(){
    let dir=std::env::temp_dir().join(format!("dvd-commit-{}",id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("reader.log"),"main debug: EOF reached").unwrap();
    fs::write(dir.join("feature.mpg"),b"partial").unwrap();
    fs::write(dir.join("convert.txt"),"preserve").unwrap();
    for size in ["","1","8"] {
        fs::write(dir.join("complete"),size).unwrap();
        assert!(start_encoder(&dir,false,false).is_err());
        assert!(crate::planner::render(&dir).unwrap_err().contains("Incomplete DVD read"));
        assert_eq!(fs::read_to_string(dir.join("convert.txt")).unwrap(),"preserve");
        assert!(!dir.join("analysis.mpg").exists());
    }
    fs::write(dir.join("complete"),"7").unwrap();
    fs::write(dir.join("reader.log"),"dvdread error: read failed\nmain debug: EOF reached").unwrap();
    assert!(start_encoder(&dir,false,false).is_err());
    assert!(dir.join("convert.txt").exists());
    fs::remove_dir_all(dir).unwrap();
}
#[cfg(test)]
#[test]
fn only_retry_encoder_failures() {
    assert!(retry_read("DVD read failed at 0x26d8d4. Clean the disc and retry."));
    assert!(retry_read("DVD reader skipped part of the movie."));
    assert!(!retry_read("Disc changed"));
    assert!(!retry_read("DVD menu cancelled"));
    assert!(!retry_read("Title duration mismatch, 2000 vs 3000 ms"));
    assert!(timing_retry("Title duration mismatch, 2000 vs 3000 ms"));
    assert!(timing_retry("Picture count mismatch: 100 vs 99"));
    assert!(!timing_retry("DVD read failed"));
    assert!(!timing_retry("Damaged DVD picture or sound"));
    assert!(encoder_retry("Encoder did not complete"));
    assert!(encoder_retry("The pipe has been ended. (os error 109)"));
    assert!(!encoder_retry(
        "Title duration mismatch, 5207869 vs 7478271 ms"
    ));
    assert!(!encoder_retry("Incomplete optical read"));
}
pub fn collect_queen(job: &Path, dest: &Path, title: &str) -> R<String> {
    let job = std::path::absolute(job).msg()?;
    let idx = record(&job.join("selection.json"))?;
    let mut cfg = Config::load();
    cfg.dest = std::path::absolute(dest).msg()?.display().to_string();
    let mut j = Job::new(job.join("feature.mpg"), None);
    j.label = idx["disc"].as_str().ok_or("Missing DVD name")?.into();
    j.name = clean(title);
    if j.name.is_empty() {
        return Err("Name the feature".into());
    }
    preflight(&cfg, &j.name)?;
    let mut previous = (0, 0);
    let mut changed = Instant::now();
    while !job.join("encoded.json").is_file() {
        let sizes = (
            file_count(&job.join("feature.mpg")),
            file_count(&job.join("encoded.mp4")),
        );
        if sizes != previous {
            previous = sizes;
            changed = Instant::now();
        }
        if changed.elapsed().as_secs() > 300 {
            return Err("No progress from DVD read or encode".into());
        }
        thread::sleep(Duration::from_secs(3));
    }
    let (tx, _rx) = std::sync::mpsc::channel();
    let result = j.finish_queen(&tx, &cfg, &job);
    use disc_library::job_notifications::{finished, Kind, Event};
    let event = if result.is_ok() { Event::Success } else { Event::Failure };
    finished(Kind::Disc, event, &j.title(), Some(&j.id), "collect");
    result?;
    Ok(j.saved.display().to_string())
}

// Older Windows builds treated the final title probe as a bad block. Reuse
// only the original title of an identical automatic retry. A new menu choice,
// a physical read error, or a different edition always disqualifies it.
fn recover_last_probe(dir:&Path,drive:&Drive,cfg:&Config)->R<Option<PathBuf>>{
    let mut dirs:Vec<_>=fs::read_dir(dir).msg()?.flatten().filter(|e|e.file_name().to_string_lossy().starts_with("play-")&&e.file_type().is_ok_and(|t|t.is_dir())).map(|e|e.path()).collect();
    dirs.sort();
    let Some(last)=dirs.pop() else{return Ok(None)};
    if last.join("complete").exists()||last.join("manual.request").exists(){return Ok(None)}
    let prev=if last.join("repeat.json").is_file(){
        let Some(prev)=dirs.pop()else{return Ok(None)};
        if record(&prev.join("selection.json"))?!=record(&last.join("repeat.json"))?{return Ok(None)}
        prev
    }else{last};
    if prev.join("complete").exists()||prev.join("navigation.read").exists()||crate::planner::damaged_source(&prev)
        ||crate::quality::Quality::from_job(&prev)?!=(cfg.quality,cfg.height){return Ok(None)}
    let idx=record(&prev.join("selection.json"))?;
    if drive.key.is_empty()||idx["identity"]!=drive.key||idx["auto_feature"]!=true||idx["navigation"]==true{return Ok(None)}
    let old=fs::read_to_string(prev.join("navigation.log")).msg()?;
    let log=fs::read_to_string(prev.join("reader.log")).msg()?;
    if old.lines().last()!=Some("DVD read failed. Check the disc and retry.")||!log.contains("dvdread error: Failed next title, trying another: ")
        ||!log.contains("-- logger module stopped --")||!crate::planner::confirmed_span(&idx,&log){return Ok(None)}
    crate::playback::check_reader(&prev)?;
    let bytes=file_count(&prev.join("feature.mpg"));
    if bytes==0||bytes/1024<idx["sectors"].as_u64().ok_or("Missing sector count")?{return Ok(None)}
    let dst=dir.join(format!("play-{}",id()));
    fs::create_dir(&dst).msg()?;
    for f in ["reader.log","navigation.log","selection.json","quality.txt"]{fs::copy(prev.join(f),dst.join(f)).msg()?;}
    fs::hard_link(prev.join("feature.mpg"),dst.join("feature.mpg")).msg()?;
    save(&dst.join("complete"),&bytes.to_string())?;
    crate::playback::complete_read(&dst)?;
    Ok(Some(dst))
}
