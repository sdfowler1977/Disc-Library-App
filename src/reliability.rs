//! Local optical drive event journal and one-row-per-disc reliability report.
use crate::{
    disc::{Drive, Io, R},
    queue::{self, Config, Job},
};
use serde_json::{json, Value as V};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::Mutex,
    time::{SystemTime, UNIX_EPOCH},
};

static WRITER: Mutex<()> = Mutex::new(());
static REPORT: Mutex<()> = Mutex::new(());
fn folder() -> PathBuf {
    if std::env::var_os("DISC_LIBRARY_DATA").is_some() {
        return queue::home().join("Disc logs");
    }
    let base = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .map(PathBuf::from)
        .unwrap_or_else(queue::home);
    base.join("Videos").join("Disc Library logs")
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn strip_build_metadata(v: &mut V) {
    if let Some(fields) = v.as_object_mut() {
        fields.remove("version");
        fields.remove("internal_build");
    }
}
fn append(mut v: V) -> R<()> {
    let _guard = WRITER.lock().map_err(|_| "Disc log unavailable")?;
    let dir = queue::home();
    fs::create_dir_all(&dir).msg()?;
    strip_build_metadata(&mut v);
    v["time_ms"] = json!(now());
    v["platform"] = json!(std::env::consts::OS);
    let mut line = v.to_string();
    let path = dir.join("disc-events.jsonl");
    if let Ok(mut f) = fs::File::open(&path) {
        use std::io::{Seek, SeekFrom};
        if f.metadata().msg()?.len() > 0 {
            f.seek(SeekFrom::End(-1)).msg()?;
            let mut last = [0u8];
            f.read_exact(&mut last).msg()?;
            if last[0] != 10 {
                line.insert(0, '\n');
            }
        }
    }
    line.push('\n');
    fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(dir.join("disc-events.jsonl"))
        .msg()?
        .write_all(line.as_bytes())
        .msg()
}
fn record(v: V) {
    if let Err(e) = append(v) {
        eprintln!("Disc log: {e}");
    }
}
pub fn drive(d: &Drive, event: &str) {
    record(json!({"event":event,"key":d.key,"kind":d.kind,"drive":d.root}));
}
fn base(j: &Job, kind: &str) -> Option<V> {
    let d = j.drive.as_ref()?;
    if d.key.is_empty() || j.attempt.is_empty() {
        return None;
    }
    Some(
        json!({"event":kind,"key":d.key,"kind":d.kind,"drive":d.root,"job":j.id,"attempt":j.attempt}),
    )
}
pub fn begin(j: &mut Job, c: &Config, approve: bool) {
    if j.drive.is_none() {
        return;
    }
    j.attempt = queue::id();
    if let Some(mut v) = base(j, "start") {
        let trigger = if j.trigger.is_empty() {
            if approve {
                "retry"
            } else {
                "command"
            }
        } else {
            j.trigger
        };
        v["trigger"] = json!(trigger);
        v["title"] = json!(j.title());
        v["manual"] = json!(j.manual.load(std::sync::atomic::Ordering::Relaxed));
        v["continued"] = json!(approve);
        v["config"] = json!({"height":c.height,"quality":c.quality.rate(),"cleanup":c.quality.texture(),"hardware":c.hw,"engine":if c.queen{"Queen"}else if c.remote{"worker"}else if c.detail{"adaptive"}else{"standard"}});
        record(v);
    }
}
fn issue(note: &str, stage: &str) -> &'static str {
    let n = note.to_lowercase();
    if n.contains("cancel") || n.contains("stopped by user") {
        return "Stopped";
    }
    if n.contains("duplicate") || n.starts_with("existing") {
        return "Duplicate";
    }
    if n.contains("audio repair") {
        return "Audio repair";
    }
    if n.contains("reinsert")
        || n.contains("disc changed")
        || n.contains("mounted dvd")
        || n.contains("finish opening the disc")
    {
        return "Drive or mount";
    }
    if [
        "menu boundary",
        "menu receipt",
        "changed title set",
        "did not confirm the end",
        "returned to its menu",
        "returned to the menu",
    ]
    .iter()
    .any(|v| n.contains(v))
    {
        return "End detection";
    }
    if n.contains("protected") || n.contains("encrypted") {
        return "Needs playable file";
    }
    if n.contains("damaged dvd")
        || n.contains("sector")
        || n.contains("incomplete dvd")
        || n.contains("incomplete optical read")
        || n.contains("read failed")
    {
        return "Disc read";
    }
    if n.contains("menu")
        || n.contains("play boundary")
        || n.contains("play did not")
        || n.contains("unsupported dvd")
        || n.contains("track must")
    {
        return "Menu or title";
    }
    if n.contains("dvd playback")
        || n.contains("skipped")
        || n.contains("incomplete feature")
        || n.contains("stopped reading")
        || n.contains("dvd reader")
    {
        return "Disc read";
    }
    if n.contains("duration")
        || n.contains("timing")
        || n.contains("audio ends")
        || n.contains("clock")
        || n.contains("cadence")
        || n.contains("chapter")
        || n.contains("picture count")
    {
        return "Timing or audio";
    }
    if n.contains("rllm") || n.contains("queen") || n.contains("planner") {
        return "Planner";
    }
    if n.contains("folder")
        || n.contains("copy verification")
        || n.contains("size mismatch")
        || n.contains("network")
        || n.contains("space")
        || stage == "Saving"
    {
        return "Storage or transfer";
    }
    if n.contains("encod") || stage == "Converting" {
        return "Encoding";
    }
    if stage == "Verifying" {
        return "Verification";
    }
    "Other"
}
fn block(note: &str) -> Option<String> {
    note.split_whitespace().find_map(|v| {
        let s = v.trim_end_matches(['.', ',']).strip_prefix("0x")?;
        (!s.is_empty() && s.len() <= 16 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| format!("0x{s}"))
    })
}
pub fn phase(j: &Job, phase: &str, note: &str) {
    if let Some(mut v) = base(j, "stage") {
        v["phase"] = json!(phase);
        v["previous"] = json!(j.phase);
        if matches!(
            phase,
            "Attention" | "Needs selection" | "Review" | "Needs file" | "Duplicate" | "Stopped"
        ) {
            v["issue"] = json!(issue(note, &j.phase));
            v["block"] = json!(block(note));
            if !note.is_empty() {
                v["message"] = json!(note);
            }
        }
        record(v);
    }
}
// Persist small progress samples, independent of the desktop window. The
// report is assembled off the read/encode thread so a slow directory never
// makes the physical drive wait for the UI.
pub fn progress(j: &Job, changed: bool) {
    if j.attempt.is_empty() || !j.active() {
        return;
    }
    thread_local! {static LAST:std::cell::Cell<u64>=const{std::cell::Cell::new(0)};}
    let t = now();
    if !LAST.with(|v| {
        if !changed && t.saturating_sub(v.get()) < 15000 {
            return false;
        }
        v.set(t);
        true
    }) {
        return;
    }
    if let Some(mut v) = base(j, "progress") {
        v["phase"] = json!(j.phase);
        v["percent"] = json!((j.pct.clamp(0., 1.) * 100.).floor() as u32);
        v["compare"] = json!(j.note == "Comparing every byte");
        record(v);
        let _ = std::thread::Builder::new()
            .name("disc-report".into())
            .spawn(|| {
                let _ = export();
            });
    }
}
pub fn step(j: &Job, event: &str, note: &str) {
    if let Some(mut v) = base(j, event) {
        if !note.is_empty() {
            v["issue"] = json!(issue(note, &j.phase));
            v["block"] = json!(block(note));
            v["message"] = json!(note);
        }
        record(v);
    }
}
pub fn selection(j: &Job, x: &V, reused: bool) {
    if let Some(mut v) = base(j, "selection") {
        v["reader"] = json!(if x["navigation"] == true {
            "playback"
        } else {
            "direct"
        });
        v["indexed"] = json!(x["batch"] == true && x["auto_feature"] == true && !reused);
        v["mapped_feature"] = json!(x["mapped_feature"] == true);
        v["first_play"] = json!(x["first_play"] == true);
        v["prior_feature"] = json!(x["prior_feature"] == true && !reused);
        v["auto_feature"] = json!(x["auto_feature"] == true && !reused);
        v["manual"] = json!(x["manual_menu"] == true && !reused);
        v["reused"] = json!(reused);
        v["cell_commands"] = json!(x["commands"].is_array());
        v["alternate_button"] = json!(x["menu_adjacent"] == true && !reused);
        if let Some(t) = x["player_ready_s"].as_u64().filter(|_| !reused) {
            v["player_ready_s"] = json!(t);
        }
        for k in [
            "title",
            "set",
            "chapter_count",
            "wide",
            "language",
            "expected_ms",
            "menu_length_ms",
            "sectors",
        ] {
            v[k] = x[k].clone();
        }
        record(v);
    }
}
pub fn finish(j: &Job) {
    if let Some(mut v) = base(j, "end") {
        v["phase"] = json!(j.phase);
        v["title"] = json!(j.title());
        if j.phase == "Saved" {
            v["bytes"] = json!(j.saved.metadata().ok().map(|m| m.len()));
        }
        record(v);
        if let Err(e) = export() {
            eprintln!("Disc report: {e}");
        }
    }
}
fn text(p: &Path) -> String {
    let mut out = Vec::new();
    if let Ok(f) = fs::File::open(p) {
        let _ = f.take(1024 * 1024).read_to_end(&mut out);
    }
    String::from_utf8_lossy(&out).into_owned()
}
fn read(p: &Path) -> V {
    serde_json::from_str(&text(p)).unwrap_or_default()
}
fn events() -> R<(Vec<V>, usize)> {
    let _guard = WRITER.lock().map_err(|_| "Disc log unavailable")?;
    let path = queue::home().join("disc-events.jsonl");
    let mut rows = vec![];
    let mut bad = 0;
    if path.exists() {
        // A torn final line, even one split inside a multibyte title,
        // cannot invalidate all the completed events that precede it.
        for l in fs::read(path)
            .msg()?
            .split(|b| *b == b'\n')
            .filter(|s| !s.is_empty())
        {
            match serde_json::from_slice::<V>(l) {
                Ok(mut v) if v["event"].is_string() => {
                    strip_build_metadata(&mut v);
                    rows.push(v);
                }
                _ => bad += 1,
            }
        }
    }
    Ok((rows, bad))
}
#[derive(Default)]
struct Disc {
    name: String,
    kind: String,
    latest: String,
    stamp: u64,
    jobs: BTreeSet<String>,
    reads: usize,
    starts: usize,
    manual: bool,
    retried: bool,
    saved: bool,
    legacy: bool,
    issues: BTreeSet<String>,
    notes: BTreeSet<String>,
    routes: BTreeSet<String>,
    triggers: Vec<String>,
    blocks: BTreeSet<String>,
    pending_detection: bool,
    missed_auto: bool,
}
impl Disc {
    fn state(&mut self, stamp: u64, name: &str, outcome: &str) {
        if stamp >= self.stamp {
            self.stamp = stamp;
            if !name.is_empty() {
                self.name = name.into();
            }
            if !outcome.is_empty() {
                self.latest = outcome.into();
            }
        }
        self.saved |= outcome == "Saved";
    }
    fn outcome(&self) -> &'static str {
        if self.saved {
            if self.manual {
                "Saved with help"
            } else if self.retried
                || self.jobs.len() > 1
                || self.starts > 1
                || !self.issues.is_empty()
            {
                "Saved after recovery"
            } else if self.legacy {
                "Saved · history incomplete"
            } else if self.triggers.first().is_some_and(|s| s == "auto") {
                "Automatic first pass"
            } else {
                "Saved on request"
            }
        } else if matches!(
            self.latest.as_str(),
            "Attention" | "Needs selection" | "Needs file" | "Review"
        ) {
            "Needs review"
        } else if self.latest == "Bonus disc" {
            "Bonus disc"
        } else if self.latest == "Stopped" {
            "Stopped"
        } else if self.latest == "Duplicate" {
            "Duplicate"
        } else if self.latest == "Interrupted" {
            "Interrupted"
        } else if self.jobs.is_empty() {
            "No job recorded"
        } else {
            "In progress"
        }
    }
    fn problem(&mut self, note: &str, stage: &str) {
        let label = issue(note, stage);
        if let Some(b) = block(note) {
            self.blocks.insert(b);
        }
        if !matches!(label, "Stopped" | "Duplicate") {
            self.issues.insert(label.into());
        }
    }
}
fn ms(id: &str) -> u64 {
    id.split('-')
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0)
        / 1_000_000
}
type Discs = BTreeMap<String, Disc>;
fn history(discs: &mut Discs, known: &BTreeMap<String, u64>, attempts: &mut Vec<V>) -> R<()> {
    let cache = queue::home().join("cache");
    if !cache.exists() {
        return Ok(());
    }
    let mut dirs: Vec<_> = fs::read_dir(cache)
        .msg()?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|f| f.is_dir()))
        .map(|e| e.path())
        .collect();
    dirs.sort();
    for dir in dirs {
        let job = text(&dir.join("job"));
        let cols: Vec<_> = job.lines().collect();
        if cols.len() < 7 {
            continue;
        }
        let id = dir
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        let proof = read(&dir.join("queen-proof.json"));
        let key = cols
            .get(10)
            .copied()
            .filter(|s| !s.is_empty())
            .or_else(|| proof["queen"]["selection"]["identity"].as_str())
            .unwrap_or("");
        if key.is_empty() {
            continue;
        }
        let d = discs.entry(key.to_owned()).or_default();
        d.kind = cols
            .get(11)
            .copied()
            .filter(|s| !s.is_empty())
            .unwrap_or("DVD")
            .into();
        d.jobs.insert(id.clone());
        let cut = known.get(&id).copied().unwrap_or(u64::MAX);
        let mut phase = cols[5].to_string();
        let mut stage_time = ms(&id);
        if !known.contains_key(&id) {
            d.legacy = true;
            for line in text(&dir.join("stages.jsonl")).lines() {
                if let Ok(row) = serde_json::from_str::<V>(line) {
                    let t = row["time"].as_u64().unwrap_or(0) * 1000;
                    if t >= stage_time
                        && !matches!(
                            cols[5],
                            "Bonus disc"
                                | "Saved"
                                | "Stopped"
                                | "Attention"
                                | "Needs selection"
                                | "Needs file"
                        )
                    {
                        phase = row["phase"].as_str().unwrap_or(cols[5]).to_owned();
                        stage_time = t;
                    }
                    if row["phase"] == "Attention" {
                        d.problem(row["message"].as_str().unwrap_or(""), "");
                    }
                }
            }
            if cols[5] == "Needs selection" || cols[5] == "Attention" || cols[5] == "Needs file" {
                d.problem(cols[6], "");
            }
            d.state(stage_time, cols[0], &phase);
            attempts.push(json!({"event":"legacy_job","time_ms":ms(&id),"key":key,"job":id,"phase":phase,"title":cols[0]}));
        } else {
            // An older job can be resumed by a newer build. Retain the
            // evidence that predates the journal without double counting it.
            for line in text(&dir.join("stages.jsonl")).lines() {
                let Ok(row) = serde_json::from_str::<V>(line) else {
                    continue;
                };
                let t = row["time"].as_u64().unwrap_or(0) * 1000;
                if t == 0 || t + 1000 > cut || row["phase"] != "Attention" {
                    continue;
                }
                d.legacy = true;
                d.retried = true;
                let message = row["message"].as_str().unwrap_or("");
                d.problem(message, "");
                attempts.push(json!({"event":"legacy_failure","time_ms":t,"key":key,"job":id,"issue":issue(message,""),"block":block(message)}));
            }
        }
        let previous = text(&dir.join("previous-verify.log"));
        if let Some(line) = previous
            .lines()
            .find(|l| l.starts_with("Audio ends at ") || l.starts_with("DVD timing mismatch"))
        {
            d.legacy = true;
            d.retried = true;
            d.problem(line, "Verifying");
            d.notes.insert("Earlier verification failed".into());
            attempts.push(json!({"event":"legacy_verification_failure","time_ms":ms(&id),"job":id,"key":key,"issue":issue(line,"Verifying")}));
        }
        if let Some(t) = proof["silent_postroll_ms"].as_u64().filter(|t| *t > 0) {
            d.notes.insert(format!("Verified silent ending ({t} ms)"));
        }
        if proof["field_timing"] == true {
            d.notes.insert("Variable frame timing".into());
        }
        let mut plays: Vec<_> = fs::read_dir(&dir)
            .msg()?
            .flatten()
            .filter(|e| {
                e.file_type().is_ok_and(|v| v.is_dir())
                    && e.file_name().to_string_lossy().starts_with("play-")
            })
            .map(|e| e.path())
            .collect();
        plays.sort();
        for p in plays {
            let pid = p.file_name().unwrap().to_string_lossy().to_string();
            let stamp = ms(pid.trim_start_matches("play-"));
            let nav = text(&p.join("navigation.log"));
            let reader = text(&p.join("reader.log"));
            let sel = read(&p.join("selection.json"));
            let manual = nav.contains("DVD control Use")
                || (sel["manual_menu"] == true && !p.join("repeat.json").exists());
            let route = if sel["navigation"] == true || reader.contains("DVDNAV_CELL_CHANGE") {
                "playback"
            } else if !reader.is_empty() {
                "direct"
            } else {
                "menu only"
            };
            d.manual |= manual;
            if route != "menu only" {
                d.reads += 1;
                d.routes.insert(route.into());
            }
            if stamp < cut {
                d.legacy = true;
            }
            if p.join("repeat.json").exists() || nav.contains("Retrying highlighted") {
                d.retried = true
            }
            if nav.contains("Different submenu opened.") {
                d.retried = true;
                d.notes
                    .insert("Tried the adjacent button after a submenu opened".into());
                d.issues.insert("Menu or title".into());
            }
            if let Some(sec) = nav.lines().find_map(|l| {
                l.strip_prefix("DVD player ready at ")?
                    .split_once("s with ")?
                    .0
                    .parse::<u64>()
                    .ok()
            }) {
                d.notes.insert(format!("DVD player ready in {sec} s"));
            }
            if nav.contains("Menu snapshot 0: -1. Activating highlighted") {
                d.notes
                    .insert("Play was attempted before a menu picture was confirmed".into());
            }
            if sel["commands"].is_array() {
                d.notes.insert("DVD uses cell commands".into());
            }
            if p.join("menu-end.json").exists() {
                d.notes.insert("Menu return after the last chapter".into());
            }
            let mut problems = BTreeSet::new();
            if nav.contains("Menu action did not open")
                || nav.contains("Automatic selection stopped")
                || nav.contains("Play did not select")
            {
                problems.insert("Menu or title");
            }
            for l in reader.lines().filter(|s| {
                s.contains("dvdread error: read failed")
                    || s.contains("skipping Cell")
                    || s.contains("DVDRead could not read")
            }) {
                if let Some(b) = block(l) {
                    d.blocks.insert(b);
                }
                problems.insert("Disc read");
            }
            if crate::planner::damaged_source(&p) {
                problems.insert("Disc read");
                d.notes.insert("Decoder reported damaged media".into());
            }
            for file in [
                "process.log",
                "verify.log",
                "read-failure.txt",
                "timing.log",
                "software.log",
            ] {
                for s in text(&p.join(file)).lines().filter(|l| {
                    l.starts_with("Title duration mismatch")
                        || l.starts_with("Audio ends")
                        || l.starts_with("Frame cadence changed")
                        || l.starts_with("DVD read failed")
                        || l.starts_with("DVD timing mismatch")
                }) {
                    problems.insert(issue(s, ""));
                }
            }
            if p.join("timing.log").exists()
                || (p.join("process.log").exists() && p.join("software.log").exists())
            {
                d.retried = true
            }
            d.issues.extend(problems.iter().map(|s| s.to_string()));
            if stamp < cut {
                attempts.push(json!({"time_ms":stamp,"job":id,"key":key,"attempt":pid,"event":"legacy_attempt","reader":route,"manual":manual,"title":sel["title"],"issues":problems,"verified":p.join("verified.json").is_file(),"read_complete":p.join("complete").is_file(),"reused":p.join("repeat.json").is_file(),"cell_commands":sel["commands"].is_array(),"menu_return":p.join("menu-end.json").is_file()}));
            }
        }
        if d.reads > 1 {
            d.retried = true;
        }
    }
    Ok(())
}

fn apply(discs: &mut Discs, rows: &[V]) {
    for row in rows {
        let Some(key) = row["key"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let d = discs.entry(key.into()).or_default();
        let event = row["event"].as_str().unwrap_or("");
        let stamp = row["time_ms"].as_u64().unwrap_or(0);
        if let Some(kind) = row["kind"].as_str() {
            d.kind = kind.into();
        }
        if let Some(job) = row["job"].as_str() {
            d.jobs.insert(job.into());
        }
        if let Some(s) = row["issue"]
            .as_str()
            .filter(|s| !matches!(*s, "Duplicate" | "Stopped"))
        {
            d.issues.insert(s.into());
        }
        if let Some(s) = row["block"].as_str() {
            d.blocks.insert(s.into());
        }
        let title = row["title"].as_str().unwrap_or("");
        match event {
            "detected" | "pending_settings" | "invalid_settings" | "auto_off" => {
                d.pending_detection = event == "detected";
                if event != "detected" {
                    d.notes.insert(event.replace('_', " "));
                }
                if d.jobs.is_empty() && !d.saved {
                    d.state(stamp, "", "Detected");
                }
            }
            "removed" => {
                if d.pending_detection {
                    d.notes.insert("Removed before a job started".into());
                    d.missed_auto = true;
                    d.issues.insert("Auto-start".into());
                    d.pending_detection = false;
                }
            }
            "maintenance_restart" | "already_running" => {
                d.pending_detection = false;
                d.notes.insert(event.replace('_', " "));
            }
            "ejected" => {
                d.notes.insert("Auto-eject confirmed".into());
            }
            "eject_skipped" => {
                d.notes.insert("Original disc no longer mounted".into());
            }
            "eject_failed" | "eject_busy" => {
                d.notes.insert(
                    if event == "eject_busy" {
                        "Drive busy at eject"
                    } else {
                        "Ejection not confirmed"
                    }
                    .into(),
                );
            }
            "review_available" => {
                d.pending_detection = false;
                d.notes.insert("Saved recovery waiting for review".into());
            }
            "already_saved" => {
                d.pending_detection = false;
                d.notes.insert("Already saved on insertion".into());
            }
            "start" => {
                d.pending_detection = false;
                d.starts += 1;
                let trigger = row["trigger"].as_str().unwrap_or("unknown");
                d.triggers.push(trigger.into());
                d.manual |= row["manual"] == true || trigger == "menu";
                d.retried |= trigger.contains("retry") || row["continued"] == true || d.starts > 1;
                d.state(stamp, title, "Scanning");
            }
            "stage" | "end" => {
                d.state(stamp, title, row["phase"].as_str().unwrap_or(""));
            }
            "selection" => {
                d.manual |= row["manual"] == true;
                if row["mapped_feature"] == true {
                    d.notes
                        .insert("Program order checked against DVD cell addresses".into());
                }
                if row["first_play"] == true {
                    d.notes.insert("Feature started from DVD first play".into());
                }
                if row["prior_feature"] == true {
                    d.notes
                        .insert("Reconfirmed a previous verified selection".into());
                }
                if row["indexed"] == true {
                    d.notes
                        .insert("Selected from the verified DVD map before opening a menu".into());
                } else if row["auto_feature"] == true {
                    d.notes
                        .insert("Feature confirmed from the title map and opening playback".into());
                }
                if row["alternate_button"] == true {
                    d.retried = true;
                    d.issues.insert("Menu or title".into());
                }
                if let Some(sec) = row["player_ready_s"].as_u64() {
                    d.notes.insert(format!("DVD player ready in {sec} s"));
                }
                if let Some(r) = row["reader"].as_str() {
                    d.routes.insert(r.into());
                }
            }
            "program_selection" => {
                d.notes
                    .insert("Selected a program from the disc plan".into());
            }
            "menu_retry" | "destination_retry" => {
                d.retried = true;
                d.notes.insert(if event == "menu_retry" {
                    "Reopened DVD for automatic Play".into()
                } else {
                    "Retried movie folder transfer".into()
                });
            }
            "manual_menu" => {
                d.manual = true;
                d.notes.insert("DVD menu controls opened".into());
            }
            "menu_return_recovered" => {
                d.issues.insert("End detection".into());
                d.retried = true;
                d.notes
                    .insert("Recovered from the local read after a menu loop".into());
            }
            "menu_return_confirmed" => {
                d.notes.insert("Menu return after the last chapter".into());
            }
            "decode_salvage" | "donor_repair" | "sector_scan" | "sectors_complete"
            | "sectors_missing" | "partial_preview" | "read_retry" | "reuse_selection"
            | "timing_retry" | "software_retry" | "input_retry" | "boundary_retry" => {
                d.retried = true;
                d.notes.insert(event.replace('_', " "));
            }
            _ => {}
        }
    }
}
fn totals(discs: &Discs, rows: &[V], bad: usize) -> V {
    let mut outcomes = BTreeMap::new();
    let mut issues = BTreeMap::new();
    for d in discs.values() {
        *outcomes.entry(d.outcome()).or_insert(0usize) += 1;
        for k in &d.issues {
            *issues.entry(k).or_insert(0usize) += 1;
        }
    }
    let count = |f: fn(&Disc) -> bool| discs.values().filter(|v| f(v)).count();
    let first = count(|d| d.outcome() == "Automatic first pass");
    let eligible = count(|d| {
        !d.legacy
            && d.triggers.first().is_some_and(|v| v == "auto")
            && !matches!(
                d.outcome(),
                "In progress" | "Stopped" | "Duplicate" | "No job recorded" | "Bonus disc"
            )
    });
    json!({"discs":discs.len(),"saved":count(|d|d.saved),"manual":count(|d|d.manual),
        "retried":count(|d|d.retried||d.jobs.len()>1),"historical":count(|d|d.legacy),
        "with_issues":count(|d|!d.issues.is_empty()),"saved_with_issues":count(|d|d.saved&&!d.issues.is_empty()),
        "both_readers":count(|d|d.routes.contains("direct") && d.routes.contains("playback")),
        "first_pass":first,"eligible_auto":eligible,"first_pass_percent":if eligible==0{V::Null}else{json!(100*first/eligible)},
        "unrecognized_events":rows.iter().filter(|r|r["event"]=="unrecognized").count(),
        "detected_without_start":count(|d|d.jobs.is_empty() && !d.saved),
        "missed_auto":count(|d|d.missed_auto),
        "outcomes":outcomes,"issues":issues,"malformed_events":bad})
}
fn collect() -> R<(Discs, Vec<V>, V)> {
    let (mut rows, bad) = events()?;
    let mut pending = BTreeMap::new();
    for r in &rows {
        let Some(id) = r["job"].as_str() else {
            continue;
        };
        match r["event"].as_str() {
            Some("start") => {
                pending.insert(id, r);
            }
            Some("end") => {
                pending.remove(id);
            }
            Some("stage" | "progress") if pending.contains_key(id) => {
                pending.insert(id, r);
            }
            _ => {}
        }
    }
    let mut interrupted = vec![];
    for (id, last) in pending {
        if queue::abandoned_job(id) {
            let terminal = matches!(
                last["phase"].as_str(),
                Some(
                    "Bonus disc"
                        | "Saved"
                        | "Attention"
                        | "Needs selection"
                        | "Stopped"
                        | "Duplicate"
                        | "Needs file"
                        | "Review"
                )
            );
            let mut end = json!({"event":"end","job":id,"key":last["key"],"attempt":last["attempt"],"time_ms":last["time_ms"],"phase":"Interrupted","inferred":true});
            if terminal {
                end["phase"] = last["phase"].clone();
            } else {
                end["issue"] = json!("Interrupted");
            }
            interrupted.push(end);
        }
    }
    rows.extend(interrupted);
    let mut known = BTreeMap::new();
    for r in &rows {
        if r["event"] == "start" {
            if let Some(id) = r["job"].as_str() {
                known
                    .entry(id.to_string())
                    .or_insert(r["time_ms"].as_u64().unwrap_or(0));
            }
        }
    }
    let mut discs = Discs::new();
    let mut all = Vec::new();
    history(&mut discs, &known, &mut all)?;
    apply(&mut discs, &rows);
    let stats = totals(&discs, &rows, bad);
    all.extend(rows);
    all.sort_by_key(|v| v["time_ms"].as_u64().unwrap_or(0));
    Ok((discs, all, stats))
}
pub fn summary() -> R<V> {
    Ok(collect()?.2)
}
#[allow(dead_code)]
fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}
fn join(set: &BTreeSet<String>) -> String {
    set.iter().cloned().collect::<Vec<_>>().join(", ")
}
fn csv(s: &str) -> String {
    let guard =
        if s.trim_start().starts_with(['=', '+', '-', '@']) || s.starts_with(['\t', '\r', '\n']) {
            "'"
        } else {
            ""
        };
    format!("\"{guard}{}\"", s.replace('"', "\"\""))
}
#[allow(dead_code)]
fn active_panel(rows: &[V]) -> String {
    let mut jobs = BTreeMap::new();
    let mut active = String::new();
    for row in rows {
        let Some(id) = row["job"].as_str() else {
            continue;
        };
        match row["event"].as_str().unwrap_or("") {
            "start" => {
                jobs.insert(id, (row["title"].as_str().unwrap_or("Disc"), row, false));
            }
            "end" => {
                jobs.remove(id);
            }
            "stage" | "progress" => {
                if let Some((_, current, saving)) = jobs.get_mut(id) {
                    *current = row;
                    *saving |= row["phase"] == "Saving" || row["compare"] == true;
                }
            }
            _ => {}
        }
    }
    for (id, (name, row, saving)) in jobs {
        let mut stage = row["phase"].as_str().unwrap_or("Scanning");
        if matches!(
            stage,
            "Attention"
                | "Needs selection"
                | "Review"
                | "Stopped"
                | "Saved"
                | "Duplicate"
                | "Needs file"
                | "Bonus disc"
        ) {
            continue;
        }
        let mut pct = row["percent"].as_u64();
        let mut stamp = row["time_ms"].as_u64().unwrap_or(0);
        let mut extra = String::new();
        if saving && stage == "Verifying" {
            stage = "Comparing the network copy";
        } else if stage == "Saving" {
            stage = "Copying to the movie folder";
        } else if stage == "Converting" || stage == "Verifying" {
            let verify = stage == "Verifying";
            if verify {
                stage = "Checking frames and audio";
            }
            if !id.is_empty() && id.bytes().all(|c| c.is_ascii_digit() || c == b'-') {
                if let Some(p) = fs::read_dir(queue::home().join("cache").join(id))
                    .into_iter()
                    .flatten()
                    .flatten()
                    .filter(|p| {
                        p.file_type().is_ok_and(|e| e.is_dir())
                            && p.file_name().to_string_lossy().starts_with("play-")
                    })
                    .max_by_key(|p| p.file_name())
                    .map(|p| p.path())
                {
                    let path = p.join(if verify { "decode.txt" } else { "convert.txt" });
                    let updated = path
                        .metadata()
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|x| x.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |x| x.as_millis() as u64);
                    let log = text(&path);
                    let us = log
                        .lines()
                        .rev()
                        .find_map(|l| l.strip_prefix("out_time_us=")?.parse::<u64>().ok());
                    let duration = read(&p.join("selection.json"))["expected_ms"]
                        .as_u64()
                        .unwrap_or(0);
                    if let Some(ms) = us
                        .map(|v| v / 1000)
                        .filter(|_| duration > 0 && updated + 2000 >= stamp)
                    {
                        stamp = stamp.max(updated);
                        pct = Some((ms.saturating_mul(100) / duration).min(100));
                        extra = format!(
                            " · {} min of about {} min",
                            ms / 60000,
                            (duration + 30000) / 60000
                        );
                    }
                }
            }
        }
        if stamp > 0 && now().saturating_sub(stamp) > 300_000 {
            extra += " · No update for over five minutes. Check the queue.";
        }
        let progress = pct
            .map(|v| format!(" · {v}%<progress max='100' value='{v}'></progress>"))
            .unwrap_or_default();
        active+=&format!("<section class='running'><h2>{}</h2><p>{}{}{}</p><small>Last update <time data-ms='{stamp}'></time></small></section>",esc(name),esc(stage),extra,progress);
    }
    active
}
fn report_text(discs: &Discs, stats: &V, rows: &[V]) -> String {
    let first = stats["first_pass_percent"]
        .as_u64()
        .map(|v| format!("{v}%"))
        .unwrap_or_else(|| "-".into());
    let mut out = String::new();
    out += "Disc Library - Local Reliability Report\n";
    out += "=======================================\n";
    out += &format!(
        "Distinct discs: {} | Saved: {} | Manual: {} | Retried: {} | Automatic first pass: {}\n",
        stats["discs"], stats["saved"], stats["manual"], stats["retried"], first
    );
    out += &format!(
        "With issues: {} | Saved after problem: {} | Eligible auto: {} | Legacy: {}\n\n",
        stats["with_issues"],
        stats["saved_with_issues"],
        stats["eligible_auto"],
        stats["historical"]
    );
    out += "Issues:\n";
    let mut counts: Vec<_> = stats["issues"].as_object().unwrap().iter().collect();
    counts.sort_by_key(|(_, v)| std::cmp::Reverse(v.as_u64()));
    if counts.is_empty() {
        out += "  No recorded problems.\n";
    } else {
        for (issue, n) in counts {
            out += &format!("  - {issue}: {n}\n");
        }
    }
    out += "\nDiscs:\n";
    let mut records: Vec<_> = discs.iter().collect();
    records.sort_by_key(|(_, d)| std::cmp::Reverse(d.stamp));
    for (key, d) in records {
        let title = if d.name.is_empty() {
            key.as_str()
        } else {
            d.name.as_str()
        };
        let issue = if d.issues.is_empty() {
            "-".into()
        } else {
            join(&d.issues)
        };
        out += &format!(
            "  * {title} [{kind}] | {outcome} | reads: {reads} | issues: {issue}\n",
            kind = d.kind,
            outcome = d.outcome(),
            reads = d.reads,
        );
    }
    let _ = rows;
    out
}
pub fn export() -> R<PathBuf> {
    let _guard = REPORT.lock().map_err(|_| "Disc report unavailable")?;
    let (discs, rows, stats) = collect()?;
    let dir = folder();
    fs::create_dir_all(&dir).msg()?;
    let mut table=String::from("\u{feff}Disc ID,Title,Media,Outcome,Last phase,Jobs,Read attempts,Manual,Retry,Historical,Readers,Issues,Read blocks,Notes\r\n");
    for (key, d) in &discs {
        let fields = [
            key.clone(),
            d.name.clone(),
            d.kind.clone(),
            d.outcome().to_string(),
            d.latest.clone(),
            d.jobs.len().to_string(),
            d.reads.to_string(),
            d.manual.to_string(),
            (d.retried || d.jobs.len() > 1).to_string(),
            d.legacy.to_string(),
            join(&d.routes),
            join(&d.issues),
            join(&d.blocks),
            join(&d.notes),
        ];
        table += &fields.iter().map(|s| csv(s)).collect::<Vec<_>>().join(",");
        table += "\r\n";
    }
    let mut journal = String::new();
    for row in &rows {
        journal += &row.to_string();
        journal.push('\n');
    }
    queue::save(
        &dir.join("Disc reliability.txt"),
        &report_text(&discs, &stats, &rows),
    )?;
    queue::save(&dir.join("Events.jsonl"), &journal)?;
    queue::save(&dir.join("Summary.json"), &stats.to_string())?;
    queue::save(&dir.join("Discs.csv"), &table)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn historical_event_build_metadata_is_read_without_exporting_it() {
        let mut row = json!({
            "event":"stage",
            "phase":"Reading",
            "version":"older-data",
            "internal_build":"older-data"
        });
        strip_build_metadata(&mut row);
        assert_eq!(row["event"], "stage");
        assert_eq!(row["phase"], "Reading");
        assert!(row.get("version").is_none());
        assert!(row.get("internal_build").is_none());
    }

    #[test]
    #[ignore = "Writes a journal in isolated DISC_LIBRARY_DATA"]
    fn journal_survives_retry_and_preserves_failure() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        let d = Drive {
            key: format!("test-{}", queue::id()),
            kind: "DVD".into(),
            label: "Test disc".into(),
            root: "D:/".into(),
        };
        let mut job = Job::new(d.root.clone(), Some(d.clone()));
        let mut cfg = Config::load();
        cfg.dest = "never-export-private-destination".into();
        drive(&d, "detected");
        job.trigger = "auto";
        begin(&mut job, &cfg, false);
        let first = job.attempt.clone();
        phase(&job, "Reading", "Opening");
        phase(&job, "Attention", "DVD read failed at 0x222. Retry.");
        job.phase = "Attention".into();
        finish(&job);
        job.trigger = "retry";
        begin(&mut job, &cfg, true);
        assert_ne!(first, job.attempt);
        selection(&job, &json!({"title":9,"navigation":true}), true);
        phase(&job, "Saved", "Done");
        job.phase = "Saved".into();
        finish(&job);
        let (discs, rows, _) = collect().unwrap();
        let state = &discs[&d.key];
        assert_eq!(state.outcome(), "Saved after recovery");
        assert!(state.blocks.contains("0x222"));
        assert!(state.issues.contains("Disc read"));
        assert_eq!(state.starts, 2);
        assert!(!json!(rows)
            .to_string()
            .contains("never-export-private-destination"));
        assert!(folder().join("Disc reliability.txt").is_file());
        assert!(text(&folder().join("Discs.csv")).contains(&d.key));
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(queue::home().join("disc-events.jsonl"))
            .unwrap();
        f.write_all(&[123, 34, 0xf0, 0x90]).unwrap();
        drop(f);
        drive(&d, "removed");
        let (rows, malformed) = events().unwrap();
        assert_eq!(malformed, 1);
        assert_eq!(rows.last().unwrap()["event"], "removed");
    }
    #[test]
    fn first_pass_is_per_disc_and_retries_persist() {
        let mut d = Discs::new();
        let set = vec![
            json!({"key":"a","event":"start","trigger":"auto","job":"1"}),
            json!({"key":"a","event":"stage","phase":"Attention","issue":"Disc read"}),
            json!({"key":"a","event":"start","trigger":"retry","job":"1"}),
            json!({"key":"a","event":"read_retry","issue":"Disc read"}),
            json!({"key":"a","event":"end","phase":"Saved"}),
            json!({"key":"b","event":"start","trigger":"auto","job":"2"}),
            json!({"key":"b","event":"end","phase":"Saved"}),
            json!({"key":"c","event":"start","trigger":"auto","job":"3"}),
            json!({"key":"c","event":"selection","manual":true}),
            json!({"key":"c","event":"end","phase":"Saved"}),
            json!({"key":"d","event":"start","trigger":"auto","job":"4"}),
            json!({"key":"d","event":"end","phase":"Stopped"}),
            json!({"key":"e","event":"unrecognized"}),
            json!({"key":"z","event":"start","trigger":"auto","job":"5"}),
            json!({"key":"z","event":"stage","phase":"Reading"}),
        ];
        apply(&mut d, &set);
        let t = totals(&d, &set, 0);
        assert_eq!(t["eligible_auto"], 3);
        assert_eq!(t["first_pass"], 1);
        assert_eq!(t["saved"], 3);
        assert_eq!(t["manual"], 1);
        assert_eq!(t["issues"]["Disc read"], 1);
        assert_eq!(t["unrecognized_events"], 1);
        assert_eq!(d["a"].outcome(), "Saved after recovery");
        assert_eq!(d["b"].outcome(), "Automatic first pass");
        assert_eq!(d["z"].outcome(), "In progress");
    }
    #[test]
    fn supplements_are_neither_failed_nor_saved_movies() {
        let mut discs = Discs::new();
        let rows = [
            json!({"key":"b","event":"detected"}),
            json!({"key":"b","event":"start","trigger":"auto","job":"1"}),
            json!({"key":"b","event":"end","phase":"Bonus disc","time_ms":2}),
        ];
        apply(&mut discs, &rows);
        let stats = totals(&discs, &rows, 0);
        assert_eq!(stats["outcomes"]["Bonus disc"], 1);
        assert_eq!(stats["eligible_auto"], 0);
        assert_eq!(stats["saved"], 0);
        let j = Job {
            phase: "Bonus disc".into(),
            ..Default::default()
        };
        assert!(!j.active() && !j.needs_review(&[]));
    }
    #[test]
    fn fresh_program_plan_is_a_first_pass() {
        let mut discs = Discs::new();
        let rows = [
            json!({"key":"a","job":"1","event":"start","trigger":"auto"}),
            json!({"key":"a","job":"1","event":"program_selection"}),
            json!({"key":"a","job":"1","event":"selection","title":3}),
            json!({"key":"a","job":"1","event":"program_selection"}),
            json!({"key":"a","job":"1","event":"selection","title":4}),
            json!({"key":"a","job":"1","event":"end","phase":"Saved"}),
        ];
        apply(&mut discs, &rows);
        assert_eq!(totals(&discs, &rows, 0)["first_pass"], 1);
    }
    #[test]
    fn disabled_auto_and_already_saved_are_not_missed_starts() {
        let mut discs = Discs::new();
        let rows = [
            json!({"key":"a","event":"auto_off"}),
            json!({"key":"a","event":"removed"}),
            json!({"key":"b","event":"detected"}),
            json!({"key":"b","event":"already_saved"}),
            json!({"key":"b","event":"removed"}),
            json!({"key":"c","event":"detected"}),
            json!({"key":"c","event":"removed"}),
            json!({"key":"preview","event":"detected"}),
            json!({"key":"preview","event":"review_available"}),
            json!({"key":"preview","event":"removed"}),
            json!({"key":"c","event":"start","trigger":"auto","job":"3"}),
            json!({"key":"c","event":"end","phase":"Saved"}),
        ];
        apply(&mut discs, &rows);
        let stats = totals(&discs, &rows, 0);
        assert_eq!(stats["missed_auto"], 1);
        assert_eq!(stats["first_pass"], 0);
        assert_eq!(stats["issues"]["Auto-start"], 1);
    }
    #[test]
    fn end_detection_and_normal_return_are_distinct() {
        let mut discs = Discs::new();
        let events = [
            json!({"key":"A","job":"10","event":"start","trigger":"auto"}),
            json!({"key":"A","job":"10","event":"selection","reader":"direct"}),
            json!({"key":"A","job":"10","event":"selection","reader":"playback"}),
            json!({"key":"A","job":"10","event":"menu_return_recovered"}),
            json!({"key":"A","job":"10","event":"end","phase":"Saved"}),
            json!({"key":"B","job":"20","event":"start","trigger":"auto"}),
            json!({"key":"B","job":"20","event":"menu_return_confirmed"}),
            json!({"key":"B","job":"20","event":"end","phase":"Saved"}),
        ];
        apply(&mut discs, &events);
        let t = totals(&discs, &events, 0);
        assert_eq!(t["issues"]["End detection"], 1);
        assert_eq!(t["saved_with_issues"], 1);
        assert_eq!(t["both_readers"], 1);
        assert_eq!(t["first_pass_percent"], 50);
        assert_eq!(
            issue("DVD reader did not confirm the end of the movie", "Reading"),
            "End detection"
        );
    }
    #[test]
    fn live_panel_separates_decode_and_copy_and_clears_on_completion() {
        let events = [
            json!({"event":"start","job":"x","title":"A <film>"}),
            json!({"event":"progress","job":"x","phase":"Verifying","percent":56}),
            json!({"event":"stage","job":"x","phase":"Saving"}),
            json!({"event":"stage","job":"x","phase":"Verifying"}),
            json!({"event":"end","job":"x","phase":"Saved"}),
        ];
        let decode = active_panel(&events[..2]);
        assert!(
            decode.contains("Checking frames and audio")
                && decode.contains("56%")
                && decode.contains("A &lt;film&gt;")
        );
        assert!(active_panel(&events[..3]).contains("Copying to the movie folder"));
        assert!(active_panel(&events[..4]).contains("Comparing the network copy"));
        assert!(active_panel(&events).is_empty());
    }
    #[test]
    fn history_and_detection_are_not_first_pass_evidence() {
        let mut d = Discs::new();
        d.insert(
            "a".into(),
            Disc {
                legacy: true,
                saved: true,
                ..Default::default()
            },
        );
        apply(
            &mut d,
            &[
                json!({"key":"b","event":"pending_settings"}),
                json!({"key":"c","event":"detected"}),
            ],
        );
        assert_eq!(d["a"].outcome(), "Saved · history incomplete");
        assert_eq!(d["b"].outcome(), "No job recorded");
        assert_eq!(totals(&d, &[], 0)["first_pass_percent"], V::Null);
    }
    #[test]
    fn disc_data_is_inert_and_errors_are_grouped() {
        assert_eq!(csv("=2+2"), "\"'=2+2\"");
        assert_eq!(esc("<script>"), "&lt;script&gt;");
        assert_eq!(
            issue(
                "Audio ends at 6630816 ms, picture at 6630999 ms",
                "Verifying"
            ),
            "Timing or audio"
        );
        assert_eq!(
            block("DVD read failed at 0x7fd. Clean the disc."),
            Some("0x7fd".into())
        );
        assert_eq!(
            issue("Movie folder unavailable", "Queued"),
            "Storage or transfer"
        );
    }
}

#[test]
fn audio_repair_not_misclassified_as_drive_or_mount() {
    assert_eq!(
        issue(
            "Audio repair target no longer matches the saved receipt.",
            "Attention"
        ),
        "Audio repair"
    );
}
