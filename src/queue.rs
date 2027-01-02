use crate::{disc::*, media};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::Sender,
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant, SystemTime},
};
pub fn home() -> PathBuf {
    crate::overrides::data_home()
}
pub fn id() -> String {
    format!(
        "{}-{}",
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        std::process::id()
    )
}
static NEXT_SAVE_SEQ: AtomicU64 = AtomicU64::new(0);

pub fn save(path: &Path, data: &str) -> R<()> {
    let (tmp, mut f) = (|| -> std::io::Result<(PathBuf, File)> {
        for attempt in 0..1024u32 {
            let seq = NEXT_SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
            let candidate = path.with_extension(format!("{}.{seq}.{attempt}.tmp", id()));
            match File::create_new(&candidate) {
                Ok(file) => return Ok((candidate, file)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "exhausted temporary save file attempts",
        ))
    })()
    .msg()?;
    if let Err(err) = f.write_all(data.as_bytes()).and_then(|_| f.sync_all()) {
        drop(f);
        let _ = fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    drop(f);
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.to_string());
    }
    Ok(())
}
#[derive(Clone, PartialEq, Debug)]
pub struct Config {
    pub dest: String,
    pub height: u32,
    pub auto: bool,
    pub eject: bool,
    pub hw: bool,
    pub detail: bool,
    pub watch: String,
    pub ai: String,
    pub remote: bool,
    pub mcp: bool,
    pub share: bool,
    pub advertise: bool,
    pub device: String,
    pub queen: bool,
    pub quality: crate::quality::Quality,
    pub extra: crate::overrides::ExtraSettings,
}
fn configured_studio_target_height() -> Option<u32> {
    if !home().join("studio.json").is_file() {
        return None;
    }
    let reg = crate::engine_cli::runtime_settings_for_keys(&["enc.target_height"], false).ok()?;
    let value = reg.get_int("enc.target_height").ok()?;
    let height = u32::try_from(value).ok()?;
    (height == 0 || ((16..=4320).contains(&height) && height % 2 == 0)).then_some(height)
}

impl Config {
    pub fn load() -> Self {
        let s = fs::read_to_string(home().join("settings")).unwrap_or_default();
        let mut l = s.lines();
        let mut next = || l.next().unwrap_or("").to_owned();
        Self {
            dest: next(),
            // Any saved target size is honoured. When row 2 is absent or blank,
            // fall back to `enc.target_height` in `studio.json` (default 1080).
            height: {
                let raw = next();
                if raw.trim().is_empty() {
                    configured_studio_target_height().unwrap_or(1080)
                } else {
                    raw.trim()
                        .parse()
                        .unwrap_or_else(|_| configured_studio_target_height().unwrap_or(1080))
                }
            },
            auto: next() == "true",
            // Baseline default: Eject after reading / saving is Off until saved On.
            eject: next() == "true",
            hw: next() != "false",
            detail: next() == "true",
            watch: next(),
            ai: next(),
            remote: next() == "true",
            mcp: next() == "true",
            share: next() == "true",
            advertise: next() == "true",
            // auto, cpu and any discovered device id are preserved. The cpu
            // default is a starting point for a missing row, not a fallback
            // that rewrites a saved device.
            device: {
                let raw = next();
                crate::queue_device::saved_device(&raw).to_owned()
            },
            queen: next() == "true",
            quality: crate::quality::Quality::parse(&next(), &next()).unwrap_or_default(),
            extra: {
                let mut ex = crate::overrides::ExtraSettings::default();
                ex.load_from_lines(l);
                ex
            },
        }
    }
    pub fn data(&self) -> String {
        format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            self.dest,
            self.height,
            self.auto,
            self.eject,
            self.hw,
            self.detail,
            self.watch,
            self.ai,
            self.remote,
            self.mcp,
            self.share,
            self.advertise,
            self.device,
            self.queen,
            self.quality.rate(),
            self.quality.texture()
        ) + &self.extra.serialize_lines()
    }
    pub fn validate(&self) -> R<()> {
        if self.queen && (!matches!(self.height, 1080 | 2160) || self.remote || self.detail) {
            return Err("Choose 1080p or 4K for the AI DVD mode and disable other enhancement modes.".into());
        }
        if self.dest.is_empty() || !Path::new(&self.dest).is_absolute() {
            return Err("Choose a movie folder first".into());
        }
        if self.remote && (self.ai.is_empty() || self.height == 0) {
            return Err("Choose an AI exchange folder and a target size".into());
        }
        for (a, b) in [
            (&self.dest, &self.watch),
            (&self.dest, &self.ai),
            (&self.ai, &self.watch),
        ] {
            if !a.is_empty() && a.eq_ignore_ascii_case(b) {
                return Err("Use separate movie, intake and AI folders".into());
            }
        }
        Ok(())
    }
}
pub fn lookup(label: &str) -> String {
    let ex = Config::load().extra;
    let titles_path = crate::overrides::resolve_titles_tsv(&home(), &ex).value;
    let custom = fs::read_to_string(titles_path).unwrap_or_default();
    let cat_override = crate::overrides::resolve_catalog_overrides(&home(), &ex).value;
    let cat_text = if cat_override.is_empty() {
        String::new()
    } else {
        fs::read_to_string(&cat_override).unwrap_or_default()
    };
    for row in custom
        .lines()
        .rev()
        .chain(cat_text.lines())
        .chain(include_str!("data/catalog.tsv").lines())
    {
        if let Some((k, v)) = row.split_once('\t') {
            if k.eq_ignore_ascii_case(label) {
                return clean(v);
            }
        }
    }
    guess(label)
}
/// Resolves a usable title for a mounted drive. A recognized label wins; a
/// generic or empty label uses the disc's own DVD-Text name; a disc that
/// states no usable name gets a stable serial-qualified working title so an
/// automatic job can start without stopping at Review.
pub(crate) fn drive_title(root: &Path, label: &str, drive: &Drive) -> String {
    let named = lookup(label);
    if !named.is_empty() {
        return named;
    }
    if drive.kind == "DVD" {
        if let Some(names) = crate::disc_optical::ifo::read_dvd_text_names(root) {
            for text in names.disc.into_iter().chain(names.titles.into_iter().flatten()) {
                let title = clean(&text);
                if !title.is_empty() && !crate::disc_identity::reads_generic(&title) {
                    return title;
                }
            }
        }
    }
    let serial = drive.key.split('-').next().unwrap_or("").trim();
    let serial: String = serial
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .take(12)
        .collect();
    let medium = if drive.kind == "DVD" { "DVD" } else { "disc" };
    if serial.is_empty() {
        format!("Untitled {medium}")
    } else {
        format!("Untitled {medium} {serial}")
    }
}
pub fn remember(label: &str, title: &str) {
    if !label.is_empty()
        && !guess(label).is_empty()
        && !label.contains(['\n', '\t', '\r'])
        && lookup(label) != title
    {
        if let Ok(mut f) = File::options()
            .append(true)
            .create(true)
            .open(home().join("titles.tsv"))
        {
            let _ = writeln!(f, "{label}\t{title}");
        }
    }
}
/// How a job should resolve a destination filename collision when the movie
/// already exists in the destination library folder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DuplicateResolution {
    /// Notify `"Duplicate"` with an existing-file quality/sync diagnostic so
    /// the user can choose Replace original, Save side-by-side, or Resync.
    #[default]
    Prompt,
    /// Save the new copy beside the original using a clean suffix such as
    /// `<Title> (AI 1080p).mp4` or `<Title> (Copy 2).mp4` for side-by-side comparison.
    SaveSideBySide,
    /// Atomically replace the existing file ONLY after the new encode passes
    /// 100% frame decode, audio verification, and byte-for-byte copy checks.
    ReplaceExisting,
}

/// Fast pure-Rust inspection of an existing movie file in the destination folder
/// used to guide automatic or one-click duplicate resolution.
#[derive(Clone, Debug, Default)]
pub struct ExistingCopyAudit {
    #[allow(dead_code)]
    pub path: PathBuf,
    pub is_dir: bool,
    pub size_bytes: u64,
    pub height: u32,
    pub video_kbps: u64,
    pub audio_delta_ms: Option<i64>,
    pub speed_drift: bool,
    pub probe_ok: bool,
    pub has_audio: bool,
    /// Present when the existing copy has an objective defect (sync mismatch,
    /// corrupt/missing audio) or is lower quality than the requested target.
    pub upgrade_or_defect_reason: Option<String>,
}

impl ExistingCopyAudit {
    pub fn duplicate_message(&self) -> String {
        if self.is_dir {
            return "Existing title or folder preserved. Rename or Save side-by-side to keep both.".into();
        }
        if let Some(reason) = &self.upgrade_or_defect_reason {
            return format!(
                "Existing copy ({reason}) — click to Replace original, Save side-by-side, or Resync audio."
            );
        }
        let gb = self.size_bytes as f64 / 1e9;
        if self.height > 0 {
            format!(
                "Existing copy ({}p, {gb:.1} GB, synced) — click to Replace original or Save side-by-side.",
                self.height
            )
        } else {
            "Existing title preserved — click to Replace original or Save side-by-side.".into()
        }
    }
}

/// Read the user's configured `disc.duplicate_policy` from `studio.json`.
pub(crate) fn configured_duplicate_policy() -> String {
    fs::read_to_string(home().join("studio.json"))
        .ok()
        .and_then(|raw| crate::settings_registry::SettingsRegistry::from_json(&raw).ok())
        .and_then(|r| r.get_text("disc.duplicate_policy").ok())
        .unwrap_or_else(|| "ask".to_owned())
}

/// Find the existing conflicting file or collection folder for `name` inside `root`.
pub(crate) fn find_existing_copy(root: &Path, name: &str) -> R<Option<PathBuf>> {
    if !root.is_dir() || name.is_empty() {
        return Ok(None);
    }
    let want = name.to_lowercase();
    for x in fs::read_dir(root).msg()? {
        let entry = x.msg()?;
        let p = entry.path();
        let same = |s: &std::ffi::OsStr| s.to_string_lossy().to_lowercase() == want;
        if entry.file_type().msg()?.is_dir() && crate::library::folder(&p) {
            if crate::library::collection_conflict(&p, name)? {
                return Ok(Some(p));
            }
            continue;
        }
        if p.file_name().is_some_and(same) || p.file_stem().is_some_and(same) {
            return Ok(Some(p));
        }
    }
    Ok(None)
}

/// Fast pure-Rust quality & A/V sync audit of an existing destination copy.
pub(crate) fn audit_existing_copy(path: &Path, cfg: &Config) -> ExistingCopyAudit {
    let mut audit = ExistingCopyAudit {
        path: path.to_path_buf(),
        is_dir: path.is_dir(),
        size_bytes: path.metadata().map(|m| m.len()).unwrap_or(0),
        ..Default::default()
    };
    if audit.is_dir {
        return audit;
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut duration_ms = 0u64;
    if matches!(ext.as_str(), "mp4" | "m4v" | "mov") {
        if let Ok(diag) = crate::media_pipeline::audio_sync::analyze_mp4_sync(path) {
            audit.probe_ok = true;
            duration_ms = diag.video_duration_ms;
            audit.speed_drift = diag.suggested_speed_ratio.is_some();
            if let Some(first_a) = diag.audio_tracks.first() {
                audit.has_audio = true;
                audit.audio_delta_ms = Some(first_a.delta_vs_video_ms);
            }
        }
    }
    if let Ok(info) = media::probe(path) {
        audit.probe_ok = true;
        audit.height = info.size.1;
        if info.audio != 0 {
            audit.has_audio = true;
        }
        if duration_ms == 0 && info.ticks > 0 {
            duration_ms = info.ticks as u64 / 10_000;
        }
    }
    if duration_ms > 1000 && audit.size_bytes > 0 {
        audit.video_kbps = (audit.size_bytes.saturating_mul(8)) / duration_ms;
    }
    let target_h = cfg.height;
    audit.upgrade_or_defect_reason = if !audit.probe_ok {
        Some("unreadable or incomplete file".into())
    } else if !audit.has_audio {
        Some("missing audio track".into())
    } else if audit.speed_drift {
        Some("audio/video clock speed drift".into())
    } else if let Some(delta) = audit.audio_delta_ms.filter(|d| d.abs() > 250) {
        Some(format!("audio/video off by {:+} ms", delta))
    } else if target_h >= 720 && audit.height > 0 && audit.height + 100 < target_h {
        Some(format!("{}p vs {}p AI target", audit.height, target_h))
    } else if cfg.queen && audit.height >= 720 && audit.video_kbps > 0 && audit.video_kbps < 4_500 {
        Some(format!(
            "low-bitrate {}p ({:.1} Mbps, likely pre-AI)",
            audit.height,
            audit.video_kbps as f64 / 1000.0
        ))
    } else {
        None
    };
    audit
}

/// Choose a clean, non-colliding side-by-side title in `root` so both copies
/// can be compared directly in the library.
pub(crate) fn unique_side_by_side_title(root: &Path, base_name: &str, cfg: &Config) -> R<String> {
    let base = clean(base_name);
    if base.is_empty() {
        return Err("Enter a valid movie title".into());
    }
    let preferred_tag = if cfg.queen || cfg.detail {
        match cfg.height {
            h if h >= 2160 => "AI 4K",
            h if h >= 1440 => "AI 2K",
            h if h >= 1080 => "AI 1080p",
            _ => "AI",
        }
    } else {
        "New"
    };
    let first = format!("{base} ({preferred_tag})");
    if find_existing_copy(root, &first)?.is_none() {
        return Ok(first);
    }
    for n in 2..=99 {
        let candidate = format!("{base} (Copy {n})");
        if find_existing_copy(root, &candidate)?.is_none() {
            return Ok(candidate);
        }
    }
    Err("Too many side-by-side copies of this title already exist".into())
}

#[derive(Clone, Debug, Default)]
pub struct Job {
    pub id: String,
    pub name: String,
    pub label: String,
    pub source: PathBuf,
    pub drive: Option<Drive>,
    pub options: Vec<Title>,
    pub pick: usize,
    pub phase: String,
    pub note: String,
    pub pct: f32,
    pub ready: PathBuf,
    pub saved: PathBuf,
    pub stop: Arc<AtomicBool>,
    pub paused: Arc<AtomicBool>,
    pub manual: Arc<AtomicBool>,
    pub trigger: &'static str,
    pub attempt: String,
    pub external: bool,
    pub worker: String,
    pub expected: u64,
    pub remote_id: String,
    pub donor: Option<PathBuf>,
    pub program: Option<(usize,usize)>,
    pub duplicate_resolution: DuplicateResolution,
    /// Bonus extras found on the job's disc, waiting for the user's review.
    pub extras: Vec<crate::bonus_extras::Extra>,
    /// Per-title failure details from the most recent bonus extras export attempt.
    pub extras_failed: Vec<crate::bonus_extras::FailedExtra>,
}
impl Job {
    pub fn new(p: PathBuf, d: Option<Drive>) -> Self {
        let label = if let Some(x) = &d {
            x.label.clone()
        } else {
            let file = p.file_name().unwrap_or_default();
            Path::new(file)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned()
        };
        Self {
            id: id(),
            name: if d
                .as_ref()
                .is_some_and(|drive| drive.key == "abed7703-ALICE_IN_WONDERLAND" || (cfg!(target_os="linux") && drive.label=="ALICE_IN_WONDERLAND"))
                && lookup(&label) == guess(&label)
            {
                "Alice in Wonderland (1951)".into()
            } else if let Some(drive) = d.as_ref() {
                drive_title(&p, &label, drive)
            } else {
                lookup(&label)
            },
            label,
            source: p,
            drive: d,
            phase: "Scanning".into(),
            ..Default::default()
        }
    }
    // A failed automatic menu attempt can be superseded by a later save.
    // Keep the original job details. Never dismiss a failed edition, a
    // partially read movie, or a failure on a different volume.
    pub fn resolved_menu<'a>(&self, jobs: &'a [Job]) -> Option<&'a Job> {
        if self.phase != "Needs selection" && (self.phase != "Attention" || !(self.note.starts_with("Menu action did not open")
            || self.note.starts_with("Play did not select a feature"))) { return None; }
        let disc = self.drive.as_ref()?;
        if disc.key.is_empty() || disc.kind != "DVD" { return None; }
        let stamp = |id: &str| id.split('-').next()?.parse::<u128>().ok();
        let failed = stamp(&self.id)?;
        jobs.iter().find(|j| j.phase == "Saved" && stamp(&j.id).is_some_and(|t| t > failed)
            && j.drive.as_ref().is_some_and(|d| d.key == disc.key && d.kind == disc.kind))
    }
    pub fn needs_review(&self, jobs: &[Job]) -> bool {
        !self.active()
            && !matches!(
                self.phase.as_str(),
                "Saved" | "Archived" | "Bonus disc" | "Skipped"
            )
            && self.resolved_menu(jobs).is_none()
    }
    pub fn active(&self) -> bool {
        matches!(
            self.phase.as_str(),
            "Scanning"
                | "Reading"
                | "Recovering"
                | "Selecting"
                | "DVD menu"
                | "Queued"
                | "Converting"
                | "Verifying"
                | "Saving"
                | "Sending"
                | "Checking"
                | "Waiting"
        )
    }
    pub fn local(&self) -> PathBuf {
        let root=home().join("cache").join(&self.id);
        if let Some((i,_))=self.program{root.join("programs").join(i.to_string())}else{root}
    }
    pub fn title(&self) -> String {
        if self.name.is_empty() {
            if self.label.is_empty() {
                "Untitled".into()
            } else {
                self.label.clone()
            }
        } else {
            self.name.clone()
        }
    }
    pub fn playable(&self) -> PathBuf {
        if let Some(p)=self.recovery_preview(){return p}
        if !self.saved.as_os_str().is_empty() {
            return self.saved.clone();
        }
        if !self.ready.as_os_str().is_empty() {
            return self.ready.clone();
        }
        self.options
            .get(self.pick)
            .and_then(|t| t.parts.first())
            .map(|s| s.path.clone())
            .unwrap_or_else(|| self.source.clone())
    }
    fn check(&self) -> R<()> {
        while !self.stop.load(Ordering::Relaxed) {
            if !self.worker.is_empty() {
                if self.signal("stop").exists() {return Err("Stopped by user".into())}
                if self.signal("pause").exists() {
                    thread::sleep(Duration::from_millis(200));
                    continue;
                }
            }
            if !self.paused.load(Ordering::Relaxed) {break;}
            thread::sleep(Duration::from_millis(100))
        }
        if self.stop.load(Ordering::Relaxed) {
            Err("Stopped by user".into())
        } else {
            Ok(())
        }
    }
    pub fn persist(&self) -> R<()> {
        let dir = self.local();
        if self.phase != "Saved" && saved_job(&dir).is_some() {
            return Err("This job was already saved. Refreshing the queue.".into());
        }
        fs::create_dir_all(&dir).msg()?;
        let extras = if self.extras.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&self.extras).map_err(|e| e.to_string())?
        };
        let extras_failed = if self.extras_failed.is_empty() {
            String::new()
        } else {
            serde_json::to_string(&self.extras_failed).map_err(|e| e.to_string())?
        };
        save(
            &dir.join("job"),
            &format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
                self.name,
                self.label,
                self.source.display(),
                self.ready.display(),
                self.saved.display(),
                self.phase,
                self.note.replace(['\r', '\n'], " "),
                self.expected,
                self.remote_id,
                self.pick,
                self.drive.as_ref().map(|x| x.key.as_str()).unwrap_or(""),
                self.drive.as_ref().map(|x| x.kind.as_str()).unwrap_or(""),
                self.donor
                    .as_ref()
                    .map(|x| x.display().to_string())
                    .unwrap_or_default(),
                extras,
                extras_failed
            ),
        )
    }
    fn event(&mut self, tx: &Sender<Job>, phase: &str, pct: f32, note: &str) {
        let transition = phase != self.phase;
        if transition {crate::reliability::phase(self,phase,note);}
        self.phase = phase.into();
        self.pct = pct;
        self.note = note.into();
        if let Some((idx,total))=self.program{
            if self.active(){
                let mut progress=self.clone();
                progress.note=format!("{idx}/{total}  ·  {}  ·  {note}",self.name);
                progress.program=None;
                progress.publish_status(transition);
                let _=tx.send(progress);
            }
            return;
        }
        self.publish_status(transition);
        crate::reliability::progress(self,transition);
        if transition && self.drive.is_some() && !self.id.is_empty() {
            // Append small stage records separately from the current job.
            // A subsequent retry must not erase the previous failure.
            let record = serde_json::json!({
                "phase": phase, "message": note,
                "time": SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_secs()
            });
            if let Ok(mut history) = fs::OpenOptions::new().create(true).append(true)
                .open(self.local().join("stages.jsonl")) {
                let _ = writeln!(history, "{record}");
            }
        }
        let _ = tx.send(self.clone());
    }
    fn notify_outcome(&self) {
        use disc_library::job_notifications::{finished, Event, Kind};
        // A review, cancellation, duplicate or bonus disc is not a failed
        // conversion. The parent owns the single result for multi-title jobs.
        let event = match self.phase.as_str() {
            "Saved" | "Archived" => Event::Success,
            "Attention" | "Needs file" | "Needs selection" => Event::Failure,
            _ => return,
        };
        let kind = if self.drive.is_some() || self.source.is_dir() {
            Kind::Disc
        } else {
            Kind::Conversion
        };
        finished(kind, event, &self.title(), Some(&self.id), &self.phase);
    }
    pub fn spawn(mut self, tx: Sender<Job>, cfg: Config, approve: bool) {
        thread::spawn(move || {
            let _owner = match self.own_job() {
                Ok(v)=>v,
                Err(e)=>{
                    self.phase="Attention".into();
                    self.note=e;
                    let _=tx.send(background_job(&self.local()).unwrap_or(self));
                    return;
                }
            };
            // A completed recovery may have been published between opening
            // the job dialog and clicking Retry. Never overwrite that receipt.
            if let Some(done) = saved_job(&self.local()) {
                let _ = tx.send(done);
                return;
            }
            crate::reliability::begin(&mut self,&cfg,approve);
            // Record the attempt before any drive, network, or engine access.
            if let Err(e) = self.persist() {
                self.event(&tx, "Attention", 0., &format!("Cannot write local job history. {e}"));
                crate::reliability::finish(&self);
                drop(_owner);
                self.notify_outcome();
                return;
            }
            let outcome = self.run(&tx, &cfg, approve);
            if let Err(e) = outcome {
                let phase = if self.check().is_err() || e=="DVD menu cancelled" {
                    "Stopped"
                } else if e.contains("-2147286263") || e.contains("Protected") {
                    "Needs file"
                } else if e.ends_with("Choose DVD menu to select Play manually.") {
                    "Needs selection"
                } else if e.starts_with("Existing") {
                    "Duplicate"
                } else {
                    "Attention"
                };
                let msg = if phase == "Needs file" {
                    "Encrypted disc. Pair a playable video file or use the intake folder."
                } else {
                    &e
                };
                let idle;
                let msg=if phase=="Attention" && msg.starts_with("Incomplete DVD") && self.recovery_preview_path().is_some(){
                    idle=format!("{msg} Safe to eject.");
                    &idle
                }else{msg};
                self.event(&tx, phase, 0.0, msg)
            }
            let _ = self.persist();
            if self.drive.is_some() {
                crate::reliability::finish(&self);
            }
            drop(_owner);
            self.notify_outcome();
        });
    }
    fn export_bonus_disc_extras(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        d: &Drive,
        scan: &crate::bonus_extras::Scan,
    ) -> R<()> {
        self.event(tx, "Bonus extras", 0.05, "Saving the bonus extras from this disc");
        let scratch = self.local().join("extras");
        let options = crate::bonus_extras::ExportOptions {
            movie: crate::bonus_extras::movie_name_from_label(&d.label),
            folder: crate::bonus_extras::configured_folder(),
            name_template: crate::bonus_extras::configured_name_template(),
            container: "auto".into(),
            height: 0,
            replace: false,
            titles: vec![],
        };
        let result = crate::bonus_extras::export_disc(
            &d.root,
            Path::new(&cfg.dest),
            &scratch,
            scan,
            &options,
            |f, stage| {
                self.event(tx, "Bonus extras", f, stage);
                Ok(())
            },
        );
        let _ = fs::remove_dir_all(&scratch);
        let report = result?;
        if report.saved.is_empty() {
            return Err("No bonus extras were saved".into());
        }
        let mut note = format!("{} bonus extras saved", report.saved.len());
        if report.duplicates_skipped > 0 {
            note.push_str(&format!(" · {} duplicate skipped", report.duplicates_skipped));
        }
        for s in &report.saved {
            if let Ok(Some(p)) = crate::library::on_save(Path::new(&cfg.dest), &s.path) {
                let _ = p;
            }
        }
        self.saved = report.saved.first().map(|s| s.path.clone()).unwrap_or_default();
        if !report.failed.is_empty() {
            self.extras =
                crate::bonus_extras::retain_failed_extras(&scan.extras, &report.failed);
            self.extras_failed = report.failed.clone();
            note.push_str(&format!(
                " · {} failed: {}",
                report.failed.len(),
                crate::bonus_extras::format_failed_extras(&report.failed)
            ));
            self.event(tx, "Extras review", 0.5, &note);
        } else {
            self.extras.clear();
            self.extras_failed.clear();
            self.event(tx, "Saved", 1., &note);
        }
        Ok(())
    }
    fn run(&mut self, tx: &Sender<Job>, cfg: &Config, approve: bool) -> R<()> {
        self.check()?;
        if let Some(d)=self.drive.clone().filter(|d|self.ready.as_os_str().is_empty() && self.donor.is_none() && sound_pending(d)){
            return self.restore_sound(tx,cfg,&d);
        }
        if self.trigger=="auto" && !self.manual.load(Ordering::Relaxed) && self.donor.is_none()
            && self.ready.as_os_str().is_empty() {
            if let Some(d)=self.drive.clone().filter(|d|crate::playback::bonus_disc(d)) {
                self.check()?;
                if !self.manual.load(Ordering::Relaxed) && drives().contains(&d) {
                    let policy=crate::bonus_extras::configured_policy();
                    let scan=if policy=="skip" {
                        None
                    } else {
                        Some(crate::bonus_extras::scan_disc(&d.root,Some(&d.label))?)
                            .filter(|s|!s.extras.is_empty())
                    };
                    match scan {
                        Some(scan) if policy=="auto" => {
                            self.export_bonus_disc_extras(tx, cfg, &d, &scan)?;
                        }
                        Some(scan) => {
                            self.extras=scan.extras;
                            let n=self.extras.len();
                            self.event(tx,"Extras review",0.5,&format!("{n} bonus extras found. Review them before saving."));
                        }
                        None => {
                            let mut note="Insert the movie disc. This DVD contains special features.";
                            if cfg.eject {
                                let result=release_disc(&d);
                                crate::reliability::step(self,result,"");
                                if matches!(result,"eject_busy"|"eject_failed"){note="Bonus DVD. Eject it and insert the movie disc.";}
                            }
                            self.event(tx,"Bonus disc",0.,note);
                        }
                    }
                    return Ok(())
                }
            }
        }
        if let Some(folder)=self.donor.take(){
            self.repair_from_folder(tx,cfg,&folder)?;
            if cfg.queen {
                let drive=self.drive.as_ref().ok_or("Missing original disc identity")?;
                if self.reusable_dvd(cfg,drive).is_none(){return Err("Repaired source did not match job settings".into())}
            }
        }
        if cfg.queen && self.drive.as_ref().is_some_and(|d|d.kind=="DVD") && self.ready.as_os_str().is_empty() {
            return self.queen_dvd(tx, cfg);
        }
        if self.ready.as_os_str().is_empty() {
            if let Some(d) = &self.drive {
                if !drives().contains(d) {
                    return Err("Reinsert the original disc to continue".into());
                }
            }
            if self.options.is_empty() {
                self.options = scan(&self.source)?;
            }
            let is_disc = self.source.is_dir();
            if !approve && (self.name.is_empty() || is_disc && review(&self.options)) {
                self.event(
                    tx,
                    "Review",
                    0.0,
                    "Confirm the movie name and feature before encoding",
                );
                return Ok(());
            }
            let t = self
                .options
                .get(self.pick)
                .ok_or("Select a feature")?
                .clone();
            if self.expected == 0 || is_disc {
                self.expected = t.secs
            }
            if t.ext == "m2ts" && t.parts.len() > 1 {
                return Err(
                    "Multi-clip playlist needs a joined source. Pair a playable file.".into(),
                );
            }
            self.name = clean(&self.name);
            if self.name.is_empty() {
                return Err("Enter a valid movie title".into());
            }
            cfg.validate()?;
            self.check_destination(tx,cfg)?;
            if is_disc {
                self.event(tx, "Queued", 0.0, "Waiting for the disc reader");
                let _permit = READER.lock().map_err(|_| "Drive worker interrupted")?;
                self.check()?;
                if let Some(d) = &self.drive {
                    if !drives().contains(d) {
                        return Err("Reinsert the original disc".into());
                    }
                }
                fs::create_dir_all(self.local()).msg()?;
                reserve(&self.local(), t.len())?;
                let p = self.local().join(format!("source-{}.{}", id(), t.ext));
                self.event(tx, "Reading", 0.0, &t.summary());
                let mut last = Instant::now();
                let pending=t.ext=="vob" && self.local().join("recovery").is_dir();
                if pending {
                    self.standard_recovery(tx,&t,&p)?;
                } else if let Err(e) = stage(&t, &p, |f, n| {
                    self.check()?;
                    if last.elapsed().as_millis() > 200 {
                        self.event(tx, "Reading", f, &n);
                        last = Instant::now()
                    }
                    Ok(())
                }) {
                    if t.ext=="vob" && e.starts_with("Read failed") {
                        self.check()?;
                        if self.drive.as_ref().is_some_and(|d|!drives().contains(d)){return Err("Disc changed during recovery".into())}
                        let prefix=self.local().join("prefix-current.part");
                        let key=self.drive.as_ref().map(|d|d.key.as_str()).unwrap_or("folder");
                        save(&self.local().join("prefix.id"),&recovery::fingerprint(&t,key)?)?;
                        fs::rename(&p,&prefix).msg()?;
                        self.standard_recovery(tx,&t,&p)?;
                        let _=fs::remove_file(prefix);
                    } else {
                        let _ = fs::remove_file(&p);
                        return Err(e);
                    }
                }
                self.ready = p;
                self.persist()?;
            } else {
                self.ready = self.source.clone()
            }
        }
        self.check()?;
        cfg.validate()?;
        self.name = clean(&self.name);
        if self.name.is_empty() {
            return Err("Enter a movie name".into());
        }
        self.check_destination(tx,cfg)?;
        self.persist()?;
        let dir = self.local();
        let guided = self.trigger == "guided_digitize";
        let steps = if guided {
            serde_json::Value::Null
        } else {
            crate::planner::pipeline_steps(None)?
        };
        let editing = steps.as_array().is_some_and(|s| !s.is_empty());
        if !guided && !editing && self.preserve_source(tx,cfg,&dir)? {
            self.clean_recovery();
            if self.source!=self.ready && self.ready.parent()==Some(&dir) &&
                self.ready.file_name().is_some_and(|n|n.to_string_lossy().starts_with("source-")){
                let _=fs::remove_file(&self.ready);
            }
            return Ok(())
        }
        let mut local = dir.join(format!("render-{}.mp4", id()));
        let stamp = self.ready.metadata().msg()?;
        let key = format!(
            "{}-{:?}-{}-{}-{}-{}-{:?}-{}",
            stamp.len(),
            stamp.modified().ok(),
            cfg.height,
            cfg.hw,
            cfg.detail,
            cfg.remote,
            cfg.quality,
            self.ready.display()
        );
        let receipt = dir.join("verified");
        let cache = fs::read_to_string(&receipt).unwrap_or_default();
        let mut rows = cache.lines();
        let match_key = rows.next() == Some(key.as_str());
        let name = rows.next().unwrap_or("");
        let cached = dir.join(name);
        let resume = !editing && match_key
            && name.starts_with("render-")
            && name.ends_with(".mp4")
            && name
                .chars()
                .all(|x| x.is_ascii_alphanumeric() || x == '.' || x == '-')
            && cached.is_file()
            && cached.metadata().msg()?.len().to_string() == rows.next().unwrap_or("")
            && media::probe(&cached).is_ok();
        if resume {
            local = cached;
        }
        let mut info = media::probe(&self.ready)?;
        if self.expected > 0
            && info.ticks > 0
            && (self.expected as f64 - info.ticks as f64 / 1e7).abs()
                > 5.0f64.max(self.expected as f64 * 0.02)
        {
            return Err(
                "Runtime differs from the selected feature. Check the file or add separately."
                    .into(),
            );
        }
        let edited = if editing {
            fs::create_dir_all(&dir).msg()?;
            let working = crate::unified_pipeline::Intermediate::new(&local)?;
            let path = working.path("mp4");
            self.event(tx, "Editing", 0.0, "Processing media operations");
            crate::unified_pipeline::studio(&self.ready, &path, &steps)?;
            self.check()?;
            info = media::probe(&path)?;
            Some(working)
        } else { None };
        let effective_height = effective_target_height(&info, cfg.height);
        let h = if cfg.remote { 0 } else { effective_height };
        self.event(
            tx,
            "Queued",
            0.0,
            "Ready for the encoder. The disc is no longer needed.",
        );
        let note = if resume {
            rows.next().unwrap_or("Verified MP4").to_owned()
        } else {
            let _permit = EncodePermit::acquire();
            self.check()?;
            let target = media::target(&info, h)?;
            let plan = crate::hw_encoder_tuning::plan(crate::hw_encoder_tuning::PlanRequest {
                platform: crate::hw_encoder_tuning::EncoderPlatform::host(),
                format: crate::hw_encoder_tuning::PictureFormat::from_rational(
                    target.0,
                    target.1,
                    info.fps.0,
                    info.fps.1,
                ),
                step: crate::hw_encoder_tuning::RateStep::from_index(cfg.quality.rate_id)
                    .unwrap_or_default(),
                hardware_preferred: cfg.hw,
                software_bitrate_kbps: cfg.quality.kbps(target.1, false),
                capabilities: &crate::hw_encoder_tuning::HardwareCapabilities::for_platform(
                    crate::hw_encoder_tuning::EncoderPlatform::host(),
                ),
            });
            reserve(
                &dir,
                (info.ticks / 10_000_000 + 1)
                    .saturating_mul(plan.reservation_bitrate_kbps() as u64 * 140 + 100_000),
            )?;
            let mut note = String::new();
            let input = edited.as_ref().map_or_else(|| self.ready.clone(), |file| file.path("mp4"));
            let multi_track_in_process = !cfg.remote && in_process_preserves_multitrack(&input);
            let in_process = guided
                || cfg!(not(windows))
                || (!cfg.remote && (cfg.quality.cleanup() || multi_track_in_process));
            for attempt in plan.attempts() {
                let hw = attempt.hardware;
                let label = if in_process {
                    "In-process encoder"
                } else if hw {
                    "Hardware preferred"
                } else {
                    "Software encoder"
                };
                let mut last = Instant::now();
                self.event(tx, "Converting", 0.0, label);
                let mut notify = |f| {
                    self.check()?;
                    if last.elapsed().as_millis() > 180 {
                        self.event(tx, "Converting", f, label);
                        last = Instant::now()
                    }
                    Ok(())
                };
                let result = if guided {
                    crate::quality::encode_using(
                        &input, &local, &info, effective_height, cfg.quality, cfg.detail,
                        None, &mut notify, crate::guided::encode_dvd,
                    )
                } else if !cfg.remote && (cfg.quality.cleanup() || multi_track_in_process) {
                    crate::quality::encode(
                        &input,
                        &local,
                        &info,
                        effective_height,
                        cfg.quality,
                        cfg.detail,
                        &mut notify,
                    )
                } else {
                    media::encode(
                        &input,
                        &local,
                        h,
                        hw,
                        cfg.detail && !cfg.remote,
                        if cfg.remote {
                            Default::default()
                        } else {
                            cfg.quality
                        },
                        &mut notify,
                    )
                };
                match result {
                    Ok(desc) => {
                        note = desc;
                        break;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&local);
                        self.check()?;
                        if !hw {
                            return Err(e);
                        }
                    }
                }
            }
            if !editing { save(
                &receipt,
                &format!(
                    "{}\n{}\n{}\n{}",
                    key,
                    local.file_name().unwrap().to_string_lossy(),
                    local.metadata().msg()?.len(),
                    note
                ),
            )?; }
            note
        };
        self.check()?;
        let mut src = local.clone();
        let mut msg = note;
        // Honour user's selected Disc Format = MKV for local File Library / converted renders too.
        let mut converted_mkv: Option<PathBuf> = None;
        if !cfg.remote && configured_output_container() == "mkv" {
            let mkv_local = dir.join(format!("render-{}.mkv", id()));
            let title_name = self.name.clone();
            let mut mkv_progress = |f: f32| -> R<()> {
                self.check()?;
                self.event(tx, "Converting", f, "Packaging converted video into MKV");
                Ok(())
            };
            let mut remux_req = crate::media_pipeline::EncodeRequest {
                source: &local,
                output: &mkv_local,
                height: 0,
                bitrate_kbps: 0,
                tags: crate::media_pipeline::MediaTags {
                    title: title_name,
                    ..Default::default()
                },
                chapters: Vec::new(),
                cleanup: Default::default(),
                deinterlace: None,
                resampler: crate::media_pipeline::scale::Resampler::Lanczos,
                frame_rate: None,
                target: None,
                pad: None,
                detail: false,
                grain: None,
                audio_stream: None,
                audio_out: None,
                neural: None,
                reframe: None,
                picture_hook: None,
                progress: &mut mkv_progress,
            };
            crate::media_pipeline::remux(&mut remux_req)?;
            src = mkv_local.clone();
            converted_mkv = Some(mkv_local);
            msg = format!("{msg}  ·  MKV");
        }
        if cfg.remote {
            let expected = media::target(&info, effective_height)?;
            if cfg.ai == "@paired" {
                let peer = crate::net::Client::load(&home().join("worker.peer"))?;
                let pause = self.paused.clone();
                let stop = self.stop.clone();
                src = dir.join(format!(
                    "remote-{}-{}.mp4",
                    cfg.height,
                    cfg.device.replace(':', "-")
                ));
                peer.render(
                    &local,
                    &src,
                    expected,
                    "realesrgan",
                    &cfg.device,
                    (cfg.quality!=Default::default()).then_some((cfg.quality.rate(),cfg.quality.texture())),
                    |phase, f, n| {
                        if phase != "Waiting" {
                            self.check()?
                        }
                        self.event(tx, phase, f, n);
                        Ok(())
                    },
                    &pause,
                    &stop,
                )?;
            } else {
                let root = PathBuf::from(&cfg.ai);
                if !root.is_dir() {
                    return Err("AI exchange folder is offline".into());
                }
                self.remote_id = id();
                let job = root.join(&self.remote_id);
                fs::create_dir(&job).msg()?;

                transfer(&local, &job.join("input.mp4"), |f| {
                    self.check()?;
                    self.event(tx, "Sending", f, "Preparing AI request");
                    Ok(())
                })?;
                save(&job.join("request.json"),&format!("{{\"schema\":1,\"width\":{},\"height\":{},\"input\":\"input.mp4\",\"output\":\"result.mp4\"}}",expected.0,expected.1))?;
                self.event(
                    tx,
                    "Waiting",
                    0.0,
                    "AI worker requested. Use Details to stop.",
                );
                self.persist()?;
                while !job.join("complete").is_file() {
                    if let Err(e) = self.check() {
                        let _ = File::create_new(job.join("cancel"));
                        return Err(e);
                    }
                    if job.join("failed").exists() {
                        return Err("AI worker reported a failure. Check its log.".into());
                    }
                    thread::sleep(Duration::from_secs(2))
                }
                src = job.join("result.mp4");
                if src.symlink_metadata().msg()?.file_type().is_symlink() {
                    return Err("Invalid AI result link".into());
                }
            }
            let out = media::probe(&src)?;
            let base = media::probe(&local)?;
            if out.size != expected
                || out.video != 0x34363248
                || out.audio != 0x1610
                || out.ticks.abs_diff(base.ticks) > 15_000_000
            {
                return Err("AI result failed size, format or duration checks".into());
            }
            msg = format!(
                "{} × {}   ·   External AI   ·   H.264 / AAC",
                out.size.0, out.size.1
            )
        }
        self.check()?;
        self.deliver(tx, cfg, &src, &msg)?;
        self.clean_recovery();
        if self.source != self.ready
            && self.ready.parent() == Some(&dir)
            && self
                .ready
                .file_name()
                .is_some_and(|s| s.to_string_lossy().starts_with("source-"))
        {
            let _ = fs::remove_file(&self.ready);
        }
        if cfg.remote && cfg.ai == "@paired" && src.parent() == Some(&dir) {
            let _ = fs::remove_file(&src);
            let _ = fs::remove_file(src.with_extension("transfer"));
        }
        if let Some(mkv_path) = converted_mkv {
            let _ = fs::remove_file(mkv_path);
        }
        let _ = fs::remove_file(local);
        if !editing { let _ = fs::remove_file(receipt); }
        Ok(())
    }
    pub(crate) fn deliver(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        src: &Path,
        msg: &str,
    ) -> R<()> {
        for n in 0..=3 {
            self.check()?;
            match self.deliver_once(tx,cfg,src,msg) {
                Err(e) if n<3 && self.drive.is_some() && self.saved.as_os_str().is_empty() && temporary_destination(&e) => {
                    self.wait_destination(tx,n,&e)?;
                }
                result=>return result
            }
        }
        unreachable!()
    }
    fn deliver_once(&mut self, tx:&Sender<Job>,cfg:&Config,src:&Path,msg:&str)->R<()>{
        let ext = src
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| e.eq_ignore_ascii_case("mkv") || e.eq_ignore_ascii_case("mp4"))
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_else(|| "mp4".to_owned());
        let (end, replace_existing) =
            preflight_for_job(cfg, &self.name, &ext, self.duplicate_resolution)?;
        let part = end.with_file_name(format!(".disc-{}.part", id()));
        let mut last = Instant::now();
        self.event(tx, "Saving", 0.0, "Copying to the movie folder");
        transfer(src, &part, |f| {
            self.check()?;
            if last.elapsed().as_millis() > 150 {
                if f < 0.5 {
                    self.event(tx, "Saving", 2.0 * f, "Copying to the movie folder")
                } else {
                    self.event(tx, "Verifying", 2.0 * f - 1.0, "Comparing every byte")
                };
                last = Instant::now()
            }
            Ok(())
        })?;
        // Replace an existing copy ONLY AFTER the new verified file has been
        // transferred and byte-checked cleanly into `.part`. Stage the old
        // copy into a temporary backup on the same volume so any publish error
        // restores the original immediately with zero data loss.
        let mut replaced_old = false;
        if let Some(old_path) = replace_existing {
            if let Err(e) = self.check() {
                let _ = fs::remove_file(&part);
                return Err(e);
            }
            let backup = old_path.with_file_name(format!(".disc-replaced-{}.bak", id()));
            if let Err(e) = fs::rename(&old_path, &backup).msg() {
                let _ = fs::remove_file(&part);
                return Err(format!("Cannot stage previous copy for replacement: {e}"));
            }
            if let Err(e) = publish(&part, &end) {
                let _ = fs::rename(&backup, &old_path);
                let _ = fs::remove_file(&part);
                return Err(e);
            }
            let _ = fs::remove_file(&backup);
            replaced_old = true;
        } else if let Err(e) = self.check().and_then(|_| publish(&part, &end)) {
            let _ = fs::remove_file(&part);
            return Err(e);
        }
        self.saved = end;
        let mut note = if replaced_old {
            format!("{msg} · Replaced previous copy")
        } else {
            msg.to_owned()
        };
        if self.trigger!="episode" {
            match crate::library::on_save(Path::new(&cfg.dest),&self.saved){
                Ok(Some(p))=>self.saved=p,
                Ok(None)=>(),
                Err(e)=>{note.push_str(" · Library review needed");crate::reliability::step(self,"organize_pending",&e);}
            }
        }
        // The same disc may carry bonus material. Offer it while the tray is
        // still open: save it automatically, or hand the decision to the user.
        if self.trigger!="episode" && self.extras.is_empty() {
            if let Some(d)=self.drive.clone().filter(|d|d.kind=="DVD") {
                if let Ok(scan)=crate::bonus_extras::scan_disc(&d.root,Some(&d.label)) {
                    if !scan.extras.is_empty() {
                        match crate::bonus_extras::configured_policy().as_str() {
                            "auto" => {
                                let movie=if self.name.trim().is_empty() {
                                    crate::bonus_extras::movie_name_from_label(&self.label)
                                } else {
                                    self.name.clone()
                                };
                                let output=self.saved.parent().unwrap_or(Path::new(&cfg.dest)).to_path_buf();
                                let scratch=self.local().join("extras");
                                let options=crate::bonus_extras::ExportOptions{
                                    movie,
                                    folder:crate::bonus_extras::configured_folder(),
                                    name_template:crate::bonus_extras::configured_name_template(),
                                    container:"auto".into(),
                                    height:0,
                                    replace:false,
                                    titles:vec![],
                                };
                                match crate::bonus_extras::export_disc(&d.root,&output,&scratch,&scan,&options,|_,_|Ok(())) {
                                    Ok(report)=>{
                                        for s in &report.saved {
                                            if let Ok(Some(p))=crate::library::on_save(&output,&s.path) {let _=p;}
                                        }
                                        let _=fs::remove_dir_all(&scratch);
                                        if !report.saved.is_empty() {
                                            note.push_str(&format!(" · {} bonus extras saved",report.saved.len()));
                                        }
                                        if !report.failed.is_empty() {
                                            self.extras=crate::bonus_extras::retain_failed_extras(&scan.extras,&report.failed);
                                            self.extras_failed=report.failed.clone();
                                            note.push_str(&format!(
                                                " · {} failed: {}",
                                                report.failed.len(),
                                                crate::bonus_extras::format_failed_extras(&report.failed)
                                            ));
                                        }
                                    }
                                    Err(e)=>{
                                        let _=fs::remove_dir_all(&scratch);
                                        self.extras=scan.extras;
                                        note.push_str(&format!(" · Bonus extras failed: {e}"));
                                    }
                                }
                            }
                            "review" => {
                                self.extras=scan.extras;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        if let Some(d)=self.drive.clone().filter(|_|cfg.eject) {
            // Record publication before invoking an OS tray command. An
            // interruption during ejection must never resubmit the movie.
            let mut receipt=self.clone();
            receipt.phase="Saved".into();
            receipt.note=msg.to_owned();
            receipt.persist()?;
            // Keep this drive occupied until the verified save and tray check
            // are both finished. The next insertion must get its own job.
            self.event(tx,"Saving",1.,"Movie verified · Ejecting the original disc");
            let result=release_disc(&d);
            crate::reliability::step(self,result,"");
            if matches!(result,"eject_failed"|"eject_busy"){
                note.push_str(" · Saved. Please check the drive tray.");
            }
        }
        // Post-save verification measures the published file against the
        // working rip; it is read-only, best-effort, and never rewrites the
        // saved media. Findings land in the verification review queue.
        if let Some(report) = crate::post_save_verification::verify_after_save(
            &self.saved,
            crate::post_save_verification::Reference::Media(src),
            &self.name,
        ) {
            let open = crate::post_save_verification::findings(&report).count();
            if open > 0 {
                note.push_str(&format!(" · Verification found {open} issue(s)"));
            }
        }
        self.event(tx, "Saved", 1.0, &note);
        self.persist()?;
        Ok(())
    }
}
static READER: Mutex<()> = Mutex::new(());
#[path="recovery.rs"]
mod recovery;
pub(crate) use recovery::{check_sector_receipt,verify_sector_bytes};
include!("dvd_queue.rs");
include!("english_repair.rs");
include!("batch.rs");
include!("preserve.rs");
#[path="chapter_rescue.rs"]
mod chapter_rescue;
pub use chapter_rescue::resume_chapters;
include!("job_status.rs");
fn read_job(dir: &Path) -> Option<Job> {
    let key = dir.file_name()?.to_str()?.to_string();
    if key.is_empty() || !key.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        return None;
    }
    let data = fs::read_to_string(dir.join("job")).ok()?;
    let mut l = data.lines();
    let mut next = || l.next().unwrap_or("").to_string();
    let mut j = Job {
        id: key,
        name: next(),
        label: next(),
        source: next().into(),
        ready: next().into(),
        saved: next().into(),
        phase: next(),
        note: next(),
        expected: next().parse().unwrap_or(0),
        remote_id: next(),
        pick: next().parse().unwrap_or_default(),
        ..Default::default()
    };
    let disc_key = next();
    let disc_kind = next();
    if !disc_key.is_empty() {
        j.drive = Some(Drive {
            root: j.source.clone(),
            label: j.label.clone(),
            key: disc_key,
            kind: disc_kind,
        });
    }
    let donor = next();
    if !donor.is_empty() {
        j.donor = Some(donor.into());
    }
    let extras_raw = next();
    if !extras_raw.trim().is_empty() {
        if let Ok(extras) = serde_json::from_str::<Vec<crate::bonus_extras::Extra>>(&extras_raw) {
            j.extras = extras;
        }
    }
    let extras_failed_raw = next();
    if !extras_failed_raw.trim().is_empty() {
        if let Ok(failed) =
            serde_json::from_str::<Vec<crate::bonus_extras::FailedExtra>>(&extras_failed_raw)
        {
            j.extras_failed = failed;
        }
    }
    if j.phase.is_empty() { return None; }
    if j.phase == "Saved" {
        if !j.saved.is_absolute() { return None; }
        j.pct = 1.0;
    }
    Some(j)
}
pub(crate) fn moved(from:&Path,to:&Path){
    if let Ok(entries)=fs::read_dir(home().join("cache")){
        for entry in entries.flatten(){
            if let Some(mut j)=saved_job(&entry.path()).filter(|j| j.saved==from){
                j.saved=to.into();
                if let Err(e)=j.persist(){eprintln!("Updating movie history: {e}")}
            }
            relocate_batch(&entry.path(),from,to);
        }
    }
}
fn saved_job(dir: &Path) -> Option<Job> {
    read_job(dir).filter(|j| j.phase == "Saved")
}

/// The cache folder of one movie job.
pub fn job_folder(id: &str) -> PathBuf {
    home().join("cache").join(id)
}

/// Load one movie job from its cache folder.
pub fn load_job(id: &str) -> R<Job> {
    read_job(&job_folder(id)).ok_or_else(|| format!("No movie job {id:?}"))
}
// Reconcile successful saves from another worker without resetting live jobs,
// in-memory review choices or the pause/cancel flags of a running conversion.
pub fn sync_saved(jobs:&mut Vec<Job>)->bool {
    let mut changed=false;
    let known: std::collections::HashMap<_,_> = jobs.iter().enumerate()
        .map(|(i,j)| (j.id.clone(),i)).collect();
    let Ok(entries)=fs::read_dir(home().join("cache")) else {return false;};
    for entry in entries.flatten(){
        let key=entry.file_name();
        let Some(id)=key.to_str() else {continue};
        let previous=known.get(id).copied();
        if previous.is_some_and(|i| jobs[i].active() && !jobs[i].external){continue;}
        if let Some(i)=previous.filter(|&i|jobs[i].phase=="Saved"){
            if let Some(sample)=saved_job(&entry.path()).filter(|j|j.saved!=jobs[i].saved){
                jobs[i].saved=sample.saved;changed=true;
            }
            continue;
        }
        let dir=entry.path();
        let result=saved_job(&dir).or_else(||background_job(&dir)).or_else(||{
            if !previous.is_some_and(|i|jobs[i].external){return None;}
            let mut stopped=read_job(&dir)?;
            if stopped.active(){stopped.phase="Stopped".into();stopped.note="Background worker exited. Retry to resume.".into();}
            Some(stopped)
        });
        if let Some(done)=result {
            if let Some(i)=previous{
                if jobs[i].external && done.external && jobs[i].phase==done.phase && jobs[i].note==done.note
                    && jobs[i].pct==done.pct && jobs[i].worker==done.worker && jobs[i].paused.load(Ordering::Relaxed)==done.paused.load(Ordering::Relaxed) { continue; }
                jobs[i]=done;
            }else{jobs.push(done);}
            changed=true;
        }
    }
    changed
}
pub fn history() -> Vec<Job> {
    let mut out = vec![];
    if let Ok(entries) = fs::read_dir(home().join("cache")) {
        for entry in entries.flatten() {
            if let Some(mut j) = read_job(&entry.path()) {
                if j.phase!="Saved" {
                    if let Some(active)=background_job(&entry.path()){out.push(active);continue;}
                }
                if j.active() {
                    j.phase = "Stopped".into();
                    j.note = "Interrupted. Retry to resume from the last complete step.".into()
                }
                if matches!(j.phase.as_str(), "Attention" | "Needs selection" | "Stopped")
                    && (j.note == "Reinsert the original DVD" || j.note == "Stopped by user"
                        || j.note.starts_with("Title duration mismatch"))
                {
                    if let Some(reason) = j.drive.as_ref().and_then(|d| last_read_problem(&entry.path(), d)) {
                        j.note = reason;
                    }
                }
                out.push(j)
            }
        }
    }
    out.sort_by(|a, b| b.id.cmp(&a.id));
    out
}

fn is_saved_video_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "mp4" | "mkv" | "m4v" | "mov" | "ts" | "m2ts" | "avi" | "webm"
            )
        })
}

fn normalize_media_key(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    if cfg!(windows) {
        raw.to_ascii_lowercase()
    } else {
        raw
    }
}

fn scan_media_files_recursive(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_file() && is_saved_video_file(&path) {
            out.push(path);
        } else if ft.is_dir() && depth < 2 && crate::library::folder(&path) {
            scan_media_files_recursive(&path, depth + 1, out);
        }
    }
}

fn folder_job_id(path: &Path) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(normalize_media_key(path).as_bytes());
    let mut hex = String::with_capacity(23);
    hex.push_str("folder:");
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn remove_cached_job_dir(id: &str) {
    if id.is_empty() || id.starts_with("folder:") {
        return;
    }
    if !id.bytes().all(|b| b.is_ascii_digit() || b == b'-') {
        return;
    }
    let _ = fs::remove_dir_all(home().join("cache").join(id));
}

/// Reconcile the `Saved` list with what actually exists on disk in the
/// configured Movies and TV folders.
///
/// - Any `Saved` job whose output file was deleted from disk is pruned (and its
///   stale cache directory removed so it never comes back on restart and
///   reinserting the disc can re-import it).
/// - Any video file present in the Movies or TV folder that has no matching
///   `Saved` job is populated as a folder-backed `Saved` entry.
/// - If neither configured folder is currently mounted/accessible, returns
///   `false` without discarding entries.
pub fn sync_folder_saved(jobs: &mut Vec<Job>, dest: &Path) -> bool {
    if dest.as_os_str().is_empty() {
        return false;
    }
    let shelves = crate::library::Settings::load(dest);
    let movies_ok = shelves.movies.is_dir();
    let tv_ok = shelves.tv.is_dir();
    if !movies_ok && !tv_ok {
        return false;
    }
    let mut changed = false;

    // 1. Prune Saved jobs whose delivered files no longer exist on disk.
    let mut stale_ids = Vec::new();
    jobs.retain(|j| {
        if j.phase != "Saved" {
            return true;
        }
        let exists = if j.id.starts_with("folder:") {
            j.saved.is_file()
        } else {
            j.saved.is_file() || j.completed_here(&shelves)
        };
        if !exists {
            stale_ids.push(j.id.clone());
            changed = true;
            false
        } else {
            true
        }
    });
    for id in stale_ids {
        remove_cached_job_dir(&id);
    }

    // 2. Scan configured Movies and TV folders for live video files.
    let mut folder_files: Vec<(PathBuf, bool)> = Vec::new();
    if movies_ok {
        let mut found = Vec::new();
        scan_media_files_recursive(&shelves.movies, 0, &mut found);
        for p in found {
            folder_files.push((p, false));
        }
    }
    if tv_ok && normalize_media_key(&shelves.tv) != normalize_media_key(&shelves.movies) {
        let mut found = Vec::new();
        scan_media_files_recursive(&shelves.tv, 0, &mut found);
        for p in found {
            folder_files.push((p, true));
        }
    }
    folder_files.sort_by(|a, b| {
        let ma = fs::metadata(&a.0).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(&b.0).and_then(|m| m.modified()).ok();
        mb.cmp(&ma).then_with(|| a.0.cmp(&b.0))
    });

    // Deduplicate existing Saved entries pointing to the same file path,
    // preferring richer cached jobs over folder-only placeholders.
    let mut seen_paths: std::collections::HashSet<String> = std::collections::HashSet::new();
    for j in jobs.iter().filter(|j| j.phase == "Saved" && !j.id.starts_with("folder:")) {
        if !j.saved.as_os_str().is_empty() {
            seen_paths.insert(normalize_media_key(&j.saved));
        }
    }
    jobs.retain(|j| {
        if j.phase != "Saved" || !j.id.starts_with("folder:") {
            return true;
        }
        let key = normalize_media_key(&j.saved);
        if seen_paths.insert(key) {
            true
        } else {
            changed = true;
            false
        }
    });

    // 3. Add folder-backed Saved entries for video files not already tracked.
    for (path, in_tv) in folder_files {
        let key = normalize_media_key(&path);
        if !seen_paths.insert(key) {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Movie")
            .to_string();
        let note = if in_tv {
            "In TV folder"
        } else {
            "In movie folder"
        };
        jobs.push(Job {
            id: folder_job_id(&path),
            name: stem.clone(),
            label: stem,
            source: path.clone(),
            saved: path,
            phase: "Saved".into(),
            note: note.into(),
            pct: 1.0,
            ..Default::default()
        });
        changed = true;
    }
    changed
}

/// Remove a single non-active job from the queue and its cache directory.
/// When `delete_file` is true and the delivered output file exists, also
/// deletes the video file from disk so unwanted rips can be removed directly.
pub fn remove_job_entry(jobs: &mut Vec<Job>, id: &str, delete_file: bool) -> R<String> {
    let Some(pos) = jobs.iter().position(|j| j.id == id) else {
        return Err("Job not found".into());
    };
    if jobs[pos].active() {
        return Err("Stop the active job before removing it.".into());
    }
    let title = jobs[pos].title();
    let saved_path = jobs[pos].saved.clone();
    let is_folder_only = jobs[pos].id.starts_with("folder:");
    if delete_file {
        if saved_path.is_file() {
            fs::remove_file(&saved_path).msg()?;
        }
    } else if is_folder_only && saved_path.is_file() {
        return Err(
            "This movie is in your folder. Choose Delete file to remove it from disk.".into(),
        );
    }
    let removed = jobs.remove(pos);
    remove_cached_job_dir(&removed.id);
    Ok(title)
}

/// Clear all finished/stopped/archived/review cached jobs from the queue and
/// cache directory without deleting any saved video files from the Movies or TV
/// folders, then resync `Saved` with what actually exists in those folders.
pub fn clear_finished_jobs(jobs: &mut Vec<Job>, dest: &Path) -> R<usize> {
    let mut removed_ids = Vec::new();
    jobs.retain(|j| {
        if j.active() || j.id.starts_with("folder:") {
            true
        } else {
            removed_ids.push(j.id.clone());
            false
        }
    });
    let count = removed_ids.len();
    for id in removed_ids {
        remove_cached_job_dir(&id);
    }
    let _ = sync_folder_saved(jobs, dest);
    Ok(count)
}
fn preflight(c: &Config, name: &str) -> R<PathBuf> {
    preflight_with_ext(c, name, "mp4")
}
fn preflight_with_ext(c: &Config, name: &str, ext: &str) -> R<PathBuf> {
    preflight_for_job(c, name, ext, DuplicateResolution::Prompt).map(|(p, _)| p)
}
fn preflight_for_job(
    c: &Config,
    name: &str,
    ext: &str,
    mode: DuplicateResolution,
) -> R<(PathBuf, Option<PathBuf>)> {
    let root = Path::new(&c.dest);
    if !root.is_dir() {
        return Err("Movie folder unavailable. Reconnect or change it in Settings.".into());
    }
    if name.is_empty() || clean(name) != name {
        return Err("Enter a valid movie title".into());
    }
    if let Some(existing) = find_existing_copy(root, name)? {
        match mode {
            DuplicateResolution::ReplaceExisting => {
                if existing.is_dir() {
                    return Err("Existing folder preserved. Rename or Save side-by-side to keep both.".into());
                }
                return Ok((root.join(format!("{name}.{ext}")), Some(existing)));
            }
            DuplicateResolution::SaveSideBySide => {
                let alt = unique_side_by_side_title(root, name, c)?;
                return Ok((root.join(format!("{alt}.{ext}")), None));
            }
            DuplicateResolution::Prompt => {
                let audit = audit_existing_copy(&existing, c);
                return Err(audit.duplicate_message());
            }
        }
    }
    Ok((root.join(format!("{name}.{ext}")), None))
}
fn transfer(src: &Path, dst: &Path, f: impl FnMut(f32) -> R<()>) -> R<()> {
    let a = File::open(src).msg()?;
    let len = a.metadata().msg()?.len();
    if let Some(dir) = dst.parent() {
        reserve(dir, len)?
    }
    if len == 0 {
        return Err("No movie data".into());
    }
    let b = File::create_new(dst).msg()?;
    // Only clean up a file created by this transfer, including on cancellation.
    let result = copy_and_verify(src, dst, a, b, len, f);
    if result.is_err() {
        let _ = fs::remove_file(dst);
    }
    result
}
fn copy_and_verify(
    src: &Path, dst: &Path, mut a: File, mut b: File, len: u64,
    mut f: impl FnMut(f32) -> R<()>,
) -> R<()> {
    let mut block = vec![0; 2 * 1024 * 1024];
    let mut other = block.clone();
    let mut done = 0u64;
    loop {
        let n = a.read(&mut block).msg()?;
        if n == 0 {
            break;
        }
        b.write_all(&block[..n]).msg()?;
        done += n as u64;
        f(done as f32 / len as f32 * 0.5)?
    }
    b.sync_all().msg()?;
    drop(b);
    let mut b = File::open(dst).msg()?;
    if b.metadata().msg()?.len() != len {
        return Err("Size mismatch".into());
    }
    let mut a = File::open(src).msg()?;
    done = 0;
    while done < len {
        let n = (len - done).min(block.len() as u64) as usize;
        a.read_exact(&mut block[..n]).msg()?;
        b.read_exact(&mut other[..n]).msg()?;
        if block[..n] != other[..n] {
            return Err("Copy verification failed".into());
        }
        done += n as u64;
        f(0.5 + done as f32 / len as f32 * 0.5)?
    }
    Ok(())
}

#[cfg(target_os="linux")]
include!("linux_fs.rs");
#[cfg(windows)]
pub(crate) fn publish(part: &Path, end: &Path) -> R<()> {
    disc_os_ffi::fs::publish_no_replace(part, end)
}
#[cfg(windows)]
fn reserve(path: &Path, n: u64) -> R<()> {
    if let Some(avail) = disc_os_ffi::fs::available_disk_bytes(path) {
        if avail < n.saturating_add(32 * 1024 * 1024) {
            return Err(format!(
                "Low space. Need {:.1} GB on {}",
                n as f64 / 1e9,
                path.display()
            ));
        }
    }
    Ok(())
}


fn sequential_mode() -> bool {
    crate::overrides::resolve_sequential(&Config::load().extra).value
}

fn parallel_encode_slots() -> usize {
    let extra = Config::load().extra;
    if crate::overrides::resolve_sequential(&extra).value {
        return 1;
    }
    let _ = crate::engine_cli::sync_memory_budget_settings();
    let resolved = crate::overrides::resolve_parallel_encodes(&extra);
    if resolved.source == crate::overrides::OverrideSource::Default
        && crate::memory_budget::shared_config().mode.is_yolo()
    {
        return crate::memory_budget::shared_system_policy()
            .runtime_limits()
            .parallel_encodes
            .max(1);
    }
    // compute.parallel_encodes is a runtime setting: the default of two is the
    // starting point, any value >= 1 is honoured, and no ceiling clamps it.
    resolved.value as usize
}

struct EncodePermit;
impl EncodePermit {
    fn gate() -> &'static (Mutex<usize>, std::sync::Condvar) {
        static GATE: std::sync::OnceLock<(Mutex<usize>, std::sync::Condvar)> =
            std::sync::OnceLock::new();
        GATE.get_or_init(|| (Mutex::new(0), std::sync::Condvar::new()))
    }
    fn acquire() -> Self {
        let (lock, cv) = Self::gate();
        let limit = parallel_encode_slots();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *active >= limit {
            active = cv.wait(active).unwrap_or_else(|e| e.into_inner());
        }
        *active += 1;
        Self
    }
}
impl Drop for EncodePermit {
    fn drop(&mut self) {
        let (lock, cv) = Self::gate();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        cv.notify_one();
    }
}

/// Treat the configured output height (e.g. 1080p or 4K) as a minimum floor,
/// never a downscale cap: if scaling to `requested_height` would shrink either
/// stored pixel dimension below the source (or keep both identical), return `0`
/// so the pipeline keeps the source's native dimensions untouched (preserving
/// 1080p, 2K DCI 2048×1080, 1440p, 4K UHD/DCI, and 8K at full resolution).
/// True when the source carries multiple audio tracks that the in-process
/// pure-Rust encoder can preserve intact, whereas the single-stream platform
/// encoder on Windows would drop additional audio tracks.
pub(crate) fn in_process_preserves_multitrack(path: &Path) -> bool {
    match crate::media_pipeline::source::detect(path) {
        Ok(crate::media_pipeline::source::SourceKind::Mp4) => {
            crate::media_pipeline::mp4::read_tracks(path).is_ok_and(|tracks| {
                let video_ok = tracks.iter().any(|t| {
                    t.is_video() && matches!(t.codec.as_str(), "avc1" | "avc3" | "av01")
                });
                let audio_tracks: Vec<_> = tracks.iter().filter(|t| t.is_audio()).collect();
                let audio_ok = audio_tracks.iter().all(|t| {
                    t.is_ac3
                        || t.codec == "mp4a"
                        || matches!(t.codec.as_str(), ".mp2" | ".mp3")
                });
                video_ok && audio_tracks.len() > 1 && audio_ok
            })
        }
        Ok(crate::media_pipeline::source::SourceKind::Matroska) => {
            crate::media_pipeline::profile::profile(path).is_ok_and(|prof| {
                prof.audio_tracks > 1 && matches!(prof.video.as_str(), "h264" | "mpeg2video")
            })
        }
        _ => false,
    }
}

pub(crate) fn effective_target_height(info: &media::Info, requested_height: u32) -> u32 {
    if requested_height == 0 {
        return 0;
    }
    match media::target(info, requested_height) {
        Ok((tw, th)) => {
            let (sw, sh) = (info.size.0 & !1, info.size.1 & !1);
            if tw < sw || th < sh || (tw == sw && th == sh) {
                0
            } else {
                requested_height
            }
        }
        Err(_) => requested_height,
    }
}
