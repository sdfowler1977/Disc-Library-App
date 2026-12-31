//! Recovery uses logical offsets in the selected feature. A sector is credited
//! only after a successful read. A sparse hole is never evidence of recovery.
use super::*;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{Seek, SeekFrom};
const SECTOR: u64 = 2048;
const BULK: u64 = 512;
const CHECKPOINT: u64 = 16384;
const MAX_ERRORS: usize = 128;

pub(super) fn fingerprint(t: &Title, key: &str) -> R<String> {
    let mut hash = Sha256::new();
    hash.update(key.as_bytes());
    hash.update(t.label.as_bytes());
    for s in &t.parts {
        hash.update(
            s.path
                .file_name()
                .ok_or("Missing segment name")?
                .as_encoded_bytes(),
        );
        hash.update(s.start.to_le_bytes());
        hash.update(s.bytes.to_le_bytes());
        hash.update(s.path.metadata().msg()?.len().to_le_bytes());
        let ifo = s.path.with_file_name(format!(
            "{}_0.IFO",
            s.path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.get(..6))
                .ok_or("Invalid DVD segment")?
        ));
        hash.update(fs::read(ifo).msg()?);
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn digest(f: &mut File, bytes: u64, mut check: impl FnMut() -> R<()>) -> R<String> {
    f.rewind().msg()?;
    let mut h = Sha256::new();
    let mut buf = vec![0; 1024 * 1024];
    let mut left = bytes;
    while left > 0 {
        check()?;
        let n = left.min(buf.len() as u64) as usize;
        f.read_exact(&mut buf[..n]).msg()?;
        h.update(&buf[..n]);
        left -= n as u64;
    }
    Ok(format!("{:x}", h.finalize()))
}
fn ranges(bits: &[u8]) -> Vec<[usize; 2]> {
    let mut holes = vec![];
    let mut i = 0;
    while i < bits.len() {
        if bits[i] != 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < bits.len() && bits[i] == 0 {
            i += 1;
        }
        holes.push([start, i - start]);
    }
    holes
}
struct Map {
    file: File,
    bits: Vec<u8>,
    tag: String,
    path: PathBuf,
    count: u64,
    errors: usize,
}
impl Map {
    fn open(dir: &Path, tag: String, total: u64, mut check: impl FnMut() -> R<()>) -> R<Self> {
        if total == 0 || total > 4_600_000 {
            return Err("Invalid DVD recovery size".into());
        }
        fs::create_dir_all(dir).msg()?;
        let path = dir.join("map.json");
        let src = dir.join("recording.part");
        let mut bits = vec![0; total as usize];
        let file;
        if path.exists() {
            let meta = record(&path)?;
            if meta["id"] != tag || meta["total"] != total {
                return Err("Disc changed. Kept the original recovery.".into());
            }
            file = fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&src)
                .msg()?;
            if file.metadata().msg()?.len() != total * SECTOR {
                return Err("Recovery recording changed".into());
            }
            bits.fill(1);
            let mut end = 0;
            for gap in meta["missing"].as_array().ok_or("Missing sector list")? {
                let start = gap[0].as_u64().ok_or("Invalid sector")?;
                let len = gap[1].as_u64().ok_or("Invalid length")?;
                if start < end || start >= total || len == 0 || len > total - start {
                    return Err("Bad sector list".into());
                }
                end = start + len;
                bits[start as usize..end as usize].fill(0);
            }
            // Check only previously credited ranges. A crash can leave new
            // uncommitted bytes in a known hole, which we deliberately reread.
            let mut map = Self {
                file,
                bits,
                tag,
                path,
                count: meta["good"].as_u64().ok_or("Missing count")?,
                errors: 0,
            };
            if map.count != map.bits.iter().map(|&x| x as u64).sum::<u64>()
                || meta["hash"] != map.checksum(&mut check)?
            {
                return Err("Recovery recording changed. Kept original data.".into());
            }
            return Ok(map);
        }
        reserve(dir, total * SECTOR)?;
        file = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&src)
            .msg()?;
        file.set_len(total * SECTOR).msg()?;
        let mut map = Self {
            file,
            bits,
            tag,
            path,
            count: 0,
            errors: 0,
        };
        map.commit(&mut check)?;
        Ok(map)
    }
    fn checksum(&mut self, mut check: impl FnMut() -> R<()>) -> R<String> {
        let mut hash = Sha256::new();
        hash.update(&self.bits);
        let mut buf = vec![0; BULK as usize * SECTOR as usize];
        for (i, chunk) in self.bits.chunks(BULK as usize).enumerate() {
            check()?;
            if chunk.iter().all(|&x| x == 0) {
                continue;
            }
            self.file
                .seek(SeekFrom::Start(i as u64 * BULK * SECTOR))
                .msg()?;
            let b = &mut buf[..chunk.len() * SECTOR as usize];
            self.file.read_exact(b).msg()?;
            for (s, flag) in b.chunks_exact(SECTOR as usize).zip(chunk) {
                if *flag != 0 {
                    hash.update(s)
                }
            }
        }
        Ok(format!("{:x}", hash.finalize()))
    }
    fn commit(&mut self, check: impl FnMut() -> R<()>) -> R<()> {
        self.file.sync_all().msg()?;
        let hash = self.checksum(check)?;
        save(&self.path,&json!({"id":self.tag,"total":self.bits.len(),"good":self.count,"sector_bytes":SECTOR,"missing":ranges(&self.bits),"hash":hash}).to_string())
    }
    fn scan(
        &mut self,
        mut read: impl FnMut(u64, &mut [u8]) -> std::io::Result<()>,
        mut tick: impl FnMut(u64, usize) -> R<()>,
    ) -> R<()> {
        let mut buf = vec![0; BULK as usize * SECTOR as usize];
        let mut checkpoint = self.count;
        let mut last_error = Instant::now();
        let started = Instant::now();
        let result = (|| -> R<()> {
            for (pass, width) in [BULK, 32, 1, 1, 1].into_iter().enumerate() {
                let backwards = pass % 2 == 1;
                let mut pending = ranges(&self.bits);
                if backwards {
                    pending.reverse()
                }
                for [start, n] in pending {
                    let mut lo = start as u64;
                    let mut hi = lo + n as u64;
                    while hi > lo {
                        tick(self.count, pass)?;
                        if self.errors >= MAX_ERRORS
                            || (self.errors > 0 && last_error.elapsed().as_secs() > 150)
                            || started.elapsed().as_secs() > 5400
                        {
                            return Ok(());
                        }
                        let len = width.min(hi - lo);
                        let pos = if backwards {
                            hi -= len;
                            hi
                        } else {
                            lo += len;
                            lo - len
                        };
                        let out = &mut buf[..(len * SECTOR) as usize];
                        match read(pos * SECTOR, out) {
                            Ok(()) => {
                                if scrambled(out) {
                                    return Err("Protected DVD. Use a playable file.".into());
                                }
                                self.file.seek(SeekFrom::Start(pos * SECTOR)).msg()?;
                                self.file.write_all(out).msg()?;
                                self.bits[pos as usize..(pos + len) as usize].fill(1);
                                self.count += len;
                                last_error = Instant::now();
                            }
                            Err(e)
                                if matches!(
                                    e.kind(),
                                    std::io::ErrorKind::PermissionDenied
                                        | std::io::ErrorKind::NotFound
                                        | std::io::ErrorKind::InvalidInput
                                ) =>
                            {
                                return Err(e.to_string())
                            }
                            Err(_) => {
                                self.errors += 1;
                            }
                        }
                        if self.count - checkpoint >= CHECKPOINT * 16 {
                            let current = self.count;
                            self.commit(|| tick(current, pass))?;
                            checkpoint = self.count;
                        }
                    }
                }
                if self.count == self.bits.len() as u64 {
                    break;
                }
            }
            Ok(())
        })();
        self.commit(|| Ok(()))?;
        result
    }
}

fn from_segments(t: &Title) -> impl FnMut(u64, &mut [u8]) -> std::io::Result<()> + '_ {
    let mut opened: Option<(usize, File)> = None;
    move |mut at, mut out| {
        for (i, part) in t.parts.iter().enumerate() {
            if at >= part.bytes {
                at -= part.bytes;
                continue;
            }
            if opened.as_ref().is_none_or(|(n, _)| *n != i) {
                opened = Some((i, File::open(&part.path)?));
            }
            let file = &mut opened.as_mut().unwrap().1;
            let n = (part.bytes - at).min(out.len() as u64) as usize;
            if let Err(e) = file
                .seek(SeekFrom::Start(part.start + at))
                .and_then(|_| file.read_exact(&mut out[..n]))
            {
                opened = None;
                return Err(e);
            }
            out = &mut out[n..];
            at = 0;
            if out.is_empty() {
                return Ok(());
            }
        }
        Err(std::io::ErrorKind::UnexpectedEof.into())
    }
}

pub(crate) fn check_sector_receipt(job: &Path) -> R<()> {
    let idx = record(&job.join("selection.json"))?;
    let m = record(&job.join("sectors.json"))?;
    let n = job.join("feature.mpg").metadata().msg()?.len();
    if n == 0
        || n % SECTOR != 0
        || m["selection"] != idx
        || idx["navigation"] == true
        || m["missing"] != json!([])
        || idx["sectors"] != n / SECTOR
        || m["bytes"] != n
        || m["sha256"].as_str().is_none_or(|s| s.len() != 64)
    {
        return Err("Incomplete sector recovery".into());
    }
    Ok(())
}
pub(crate) fn verify_sector_bytes(job: &Path) -> R<()> {
    if job.join("sectors.json").exists() {
        check_sector_receipt(job)?;
        let mut f = File::open(job.join("feature.mpg")).msg()?;
        let n = f.metadata().msg()?.len();
        if record(&job.join("sectors.json"))?["sha256"] != digest(&mut f, n, || Ok(()))? {
            return Err("Recovered DVD bytes changed".into());
        }
    }
    Ok(())
}

fn recovery_root() -> PathBuf {
    if std::env::var_os("DISC_LIBRARY_DATA").is_some() {
        return home().join("Recovery");
    }
    std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
        .map(PathBuf::from)
        .unwrap_or_else(home)
        .join("Videos")
        .join("Disc Library recovery")
}
impl Job {
    pub(super) fn clean_recovery(&self) {
        if self.phase != "Saved" {
            return;
        }
        let dir = self.local();
        if let Ok(items) = fs::read_dir(dir.join("recovery")) {
            for e in items
                .flatten()
                .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            {
                let p = e.path();
                if p.join("map.json").is_file() && e.file_name().to_string_lossy().len() == 64 {
                    let _ = fs::remove_file(p.join("recording.part"));
                    let _ = fs::remove_file(p.join("map.json"));
                    let _ = fs::remove_dir(p);
                }
            }
        }
        if let Ok(items) = fs::read_dir(dir) {
            for e in items.flatten() {
                let name = e.file_name();
                let name = name.to_string_lossy();
                if name.starts_with("prefix-") && name.ends_with(".part") {
                    let _ = fs::remove_file(e.path());
                }
                if name.starts_with("play-")
                    && e.file_type().is_ok_and(|t| t.is_dir())
                    && e.path().join("read-failure.txt").is_file()
                {
                    let _ = fs::remove_file(e.path().join("feature.mpg"));
                }
            }
        }
    }
    pub fn recovery_folder(&self) -> PathBuf {
        recovery_root().join(&self.id)
    }
    pub fn recovery_preview(&self) -> Option<PathBuf> {
        if self.phase == "Saved" || self.active() {
            return None;
        }
        self.recovery_preview_path()
    }
    pub(super) fn recovery_preview_path(&self) -> Option<PathBuf> {
        let p = self.recovery_folder().join("latest.txt");
        let name = fs::read_to_string(p).ok()?;
        let name = name.trim();
        if !name.ends_with(".mp4")
            || name.contains(['/', '\\', ':'])
            || name.contains("..")
            || name.chars().any(char::is_control)
        {
            return None;
        }
        let path = self.recovery_folder().join(name);
        path.is_file().then_some(path)
    }
    fn rescue(
        &mut self,
        tx: &Sender<Job>,
        t: &Title,
        key: &str,
        dir: &Path,
        drive: Option<&Drive>,
    ) -> R<Option<PathBuf>> {
        if t.ext != "vob"
            || t.parts.is_empty()
            || t.parts
                .iter()
                .any(|s| s.bytes == 0 || s.start % SECTOR != 0 || s.bytes % SECTOR != 0)
        {
            return Err("No aligned DVD sectors for recovery".into());
        }
        let tag = fingerprint(t, key)?;
        let total = t.len() / SECTOR;
        let data = dir.join(&tag);
        let mut map = Map::open(&data, tag.clone(), total, || self.check())?;
        let layout = t
            .parts
            .iter()
            .map(|s| {
                json!([
                    s.path.file_name().and_then(|v| v.to_str()),
                    s.start,
                    s.bytes
                ])
            })
            .collect::<Vec<_>>();
        save(&dir.join("layout.json"),&json!({"key":key,"tag":tag,"label":t.label,"secs":t.secs,"parts":layout,"total":total,"queen":self.drive.as_ref().is_some_and(|_|self.local().join("recovery/queen.json").exists())}).to_string())?;
        if map.count == 0 && !dir.join("queen.json").exists() {
            let seed = self.local().join("prefix-current.part");
            if let Ok(mut f) = File::open(&seed) {
                let n = f.metadata().msg()?.len();
                if n > 0
                    && n <= t.len()
                    && n % SECTOR == 0
                    && fs::read_to_string(self.local().join("prefix.id"))
                        .ok()
                        .as_deref()
                        == Some(&tag)
                {
                    map.file.rewind().msg()?;
                    if std::io::copy(&mut f, &mut map.file).msg()? != n {
                        return Err("Incomplete recovery prefix".into());
                    }
                    map.count = n / SECTOR;
                    map.bits[..map.count as usize].fill(1);
                    map.commit(|| self.check())?;
                }
            }
        }
        let old = map.count;
        self.event(
            tx,
            "Recovering",
            old as f32 / total as f32,
            "Keeping good DVD sectors and looking for unreadable areas",
        );
        crate::reliability::step(self, "sector_scan", "");
        let mut last = Instant::now();
        let mut last_drive = Instant::now();
        let mut phase = usize::MAX;
        map.scan(from_segments(t), |n, pass| {
            self.check()?;
            if last_drive.elapsed().as_secs() >= 5 {
                if drive.is_some_and(|d| !drives().contains(d)) {
                    return Err("Disc changed during recovery".into());
                }
                last_drive = Instant::now();
            }
            if last.elapsed().as_millis() >= 400 || phase != pass {
                self.event(
                    tx,
                    "Recovering",
                    n as f32 / total as f32,
                    &format!(
                        "{} · {n} of {total} sectors kept",
                        [
                            "Reading around damage",
                            "Retrying small blocks",
                            "Retrying sectors",
                            "Reverse retry",
                            "Final sector retry"
                        ][pass]
                    ),
                );
                last = Instant::now();
                phase = pass;
            }
            Ok(())
        })?;
        if drive.is_some_and(|d| !drives().contains(d)) || fingerprint(t, key)? != tag {
            return Err("Disc changed during recovery".into());
        }
        self.check()?;
        let path = data.join("recording.part");
        let report = json!({"disc":key,"title":t.label,"sector_bytes":SECTOR,"total":total,"previously_read":old,"read":map.count,"read_errors":map.errors,"missing_start_and_count":ranges(&map.bits)});
        save(&dir.join("result.json"), &report.to_string())?;
        if map.count == total {
            crate::reliability::step(self, "sectors_complete", "");
            return Ok(Some(path));
        }
        crate::reliability::step(self, "sectors_missing", "Unreadable sectors");
        Ok(None)
    }
    pub(super) fn salvage<T>(
        &mut self,
        tx: &Sender<Job>,
        input: &Path,
        reason: &str,
        audio: Option<u64>,
    ) -> R<T> {
        self.check()?;
        let dir = self.recovery_folder();
        fs::create_dir_all(&dir).msg()?;
        let stamp = id();
        let temp = dir.join(format!("{stamp}.part.mp4"));
        let short = clean(&self.title()).chars().take(40).collect::<String>();
        let name = format!("Incomplete-{short}-{stamp}.mp4");
        let note=format!("{} — incomplete DVD recovery\n{}\nThe copy holds the material that could be read. The recording may skip or lose sync near damaged material. Keep the DVD. Retry can recover more readable data. This copy is excluded from the verified library.\n",self.title(),reason);
        save(&dir.join("Recovery.txt"), &note)?;
        let report = self.local().join("recovery/result.json");
        if report.is_file() {
            save(
                &dir.join("Sectors.json"),
                &fs::read_to_string(report).msg()?,
            )?;
        }
        if self.look_for_scenes(tx, &dir).is_err() {
            self.check()?;
        }
        if file_count(input) == 0 {
            return Err("No readable video for recovery. Keep the DVD and retry.".into());
        }
        self.event(
            tx,
            "Recovering",
            0.,
            "Creating an incomplete review copy in Videos",
        );
        // The pictures of the program stream are decoded and encoded in
        // process, so the copy holds the material that could be read. The
        // sound of the chosen track is carried across unchanged.
        let salvage_title = self.title();
        let mut progress = |fraction: f32| {
            self.event(
                tx,
                "Recovering",
                fraction,
                "Reading the readable part of the disc",
            );
            Ok(())
        };
        let mut request = crate::media_pipeline::EncodeRequest {
            source: input,
            output: &temp,
            height: 0,
            bitrate_kbps: 3000,
            tags: crate::media_pipeline::MediaTags {
                title: salvage_title,
                ..crate::media_pipeline::MediaTags::default()
            },
            chapters: Vec::new(),
            cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
            deinterlace: None,
            resampler: crate::media_pipeline::scale::Resampler::Bicubic,
            frame_rate: None,
            target: None,
            pad: None,
            detail: false,
            grain: None,
            audio_stream: audio.map(|v| (v & 255) as u8),
            audio_out: None,
            neural: None,
            reframe: None,
            progress: &mut progress,
        };
        if crate::media_pipeline::encode(&mut request).is_err()
            || file_count(&temp) == 0
            || media::probe(&temp).is_err()
        {
            let _ = fs::remove_file(&temp);
            return Err(
                "Could not create a playable preview. Readable data retained for retry.".into(),
            );
        }
        publish(&temp, &dir.join(&name))?;
        save(&dir.join("latest.txt"), &name)?;
        crate::reliability::step(self, "partial_preview", "");
        Err("Incomplete DVD · Review copy in Videos. Retry to recover missing data.".into())
    }
    pub(super) fn standard_recovery(&mut self, tx: &Sender<Job>, t: &Title, dest: &Path) -> R<()> {
        let drive = self.drive.clone();
        let key = drive.as_ref().map(|d| d.key.as_str()).unwrap_or("folder");
        let dir = self.local().join("recovery");
        if dir.join("queen.json").exists() {
            return Err("Use the AI DVD mode for this recovery or start a new job".into());
        }
        let path = self.rescue(tx, t, key, &dir, drive.as_ref())?;
        if let Some(path) = path {
            copy_recovered(&path, dest, || self.check())?;
            return Ok(());
        }
        let path = dir.join(fingerprint(t, key)?).join("recording.part");
        let reason = missing_note(&dir)?;
        self.salvage(tx, &path, &reason, None)
    }
    fn try_chapter_rescue(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        drive: &Drive,
        idx: &Value,
        job: &Path,
    ) -> Option<R<PathBuf>> {
        if !job.join("read-failure.txt").is_file() {
            return None;
        }
        match self.continue_movie(tx, cfg, drive, idx, job) {
            Ok(saved_path) => {
                if self.phase == "Saved" {
                    Some(Ok(saved_path))
                } else {
                    Some(Err(format!(
                        "Repaired movie saved to {}.",
                        saved_path.display()
                    )))
                }
            }
            Err(e) => {
                if let Err(stop) = self.check() {
                    return Some(Err(stop));
                }
                crate::reliability::step(self, "chapter_recovery_stopped", &e);
                None
            }
        }
    }

    pub(super) fn queen_recovery(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        drive: &Drive,
        idx: &Value,
        job: &Path,
        reason: &str,
    ) -> R<PathBuf> {
        self.check()?;
        let dir = self.local().join("recovery");
        let audio = crate::playback::reader_audio(idx);
        let backup = || {
            fs::read_dir(job.parent().unwrap())
                .ok()?
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("play-"))
                .filter(|e| {
                    record(&e.path().join("selection.json")).is_ok_and(|v| {
                        v["identity"] == idx["identity"]
                            && v["title"] == idx["title"]
                            && v["audio_id"] == idx["audio_id"] && v["reader_audio"]==idx["reader_audio"]
                    })
                })
                .map(|e| e.path().join("feature.mpg"))
                .max_by_key(|p| file_count(p))
        };
        let fallback = backup().unwrap_or_else(|| job.join("feature.mpg"));
        let title = match crate::playback::sector_title(&drive.root, idx, &drive.key) {
            Ok(t) => t,
            Err(_) => {
                if let Some(res) = self.try_chapter_rescue(tx, cfg, drive, idx, job) {
                    return res;
                }
                return self.salvage(tx, &fallback, reason, audio);
            }
        };
        fs::create_dir_all(&dir).msg()?;
        save(&dir.join("queen.json"), &idx.to_string())?;
        let path = match self.rescue(tx, &title, &drive.key, &dir, Some(drive)) {
            Ok(Some(path)) => path,
            Ok(None) => {
                if let Some(res) = self.try_chapter_rescue(tx, cfg, drive, idx, job) {
                    return res;
                }
                let path = dir
                    .join(fingerprint(&title, &drive.key)?)
                    .join("recording.part");
                let missing = missing_note(&dir)?;
                return self.salvage(tx, &path, &missing, audio);
            }
            Err(e) if e.contains("Protected") && file_count(&fallback) > 0 => {
                if let Some(res) = self.try_chapter_rescue(tx, cfg, drive, idx, job) {
                    return res;
                }
                return self.salvage(tx, &fallback, reason, audio);
            }
            Err(e) => return Err(e),
        };
        self.install_sectors(
            tx,
            idx,
            &path,
            &fs::read_to_string(job.join("quality.txt")).msg()?,
            title.len(),
        )
    }
    fn install_sectors(
        &mut self,
        tx: &Sender<Job>,
        idx: &Value,
        path: &Path,
        quality: &str,
        bytes: u64,
    ) -> R<PathBuf> {
        if idx["sectors"] != bytes / SECTOR || file_count(path) != bytes {
            return Err("Incomplete sector recovery".into());
        }
        let recovered = self.local().join(format!("play-{}", id()));
        fs::create_dir(&recovered).msg()?;
        let mut selected = idx.clone();
        selected["navigation"] = json!(false);
        selected["sector_recovery"] = json!(true);
        save(&recovered.join("selection.json"), &selected.to_string())?;
        save(&recovered.join("quality.txt"), quality)?;
        self.event(tx, "Checking", 0., "Verifying recovered DVD sectors");
        let hash = copy_recovered(&path, &recovered.join("feature.mpg"), || self.check())?;
        save(
            &recovered.join("sectors.json"),
            &json!({"selection":selected,"missing":[],"sha256":hash,"bytes":bytes}).to_string(),
        )?;
        check_sector_receipt(&recovered)?;
        save(&recovered.join("complete"), &bytes.to_string())?;
        self.expected = idx["expected_ms"].as_u64().unwrap_or(0) / 1000;
        Ok(recovered)
    }
}
fn missing_note(dir: &Path) -> R<String> {
    let report = record(&dir.join("result.json"))?;
    Ok(format!(
        "{} of {} DVD sectors recovered. See Sectors.json for missing ranges.",
        report["read"], report["total"]
    ))
}
fn copy_recovered(src: &Path, dst: &Path, mut check: impl FnMut() -> R<()>) -> R<String> {
    let mut a = File::open(src).msg()?;
    let n = a.metadata().msg()?.len();
    let expected = digest(&mut a, n, &mut check)?;
    let mut b = File::create_new(dst).msg()?;
    a.rewind().msg()?;
    let mut buf = vec![0; 1024 * 1024];
    loop {
        check()?;
        let got = a.read(&mut buf).msg()?;
        if got == 0 {
            break;
        }
        b.write_all(&buf[..got]).msg()?
    }
    b.sync_all().msg()?;
    drop(b);
    if file_count(dst) != n || digest(&mut File::open(dst).msg()?, n, check)? != expected {
        return Err("Sector copy verification failed".into());
    }
    Ok(expected)
}

// Compare every readable byte before taking even one sector from another copy.
// Length, VOB layout and IFO fingerprint alone cannot establish an identical cut.
fn compare_known(map: &mut Map, t: &Title, mut tick: impl FnMut(u64) -> R<()>) -> R<()> {
    if map.count == 0 {
        return Err("No original sectors to compare".into());
    }
    let mut read = from_segments(t);
    let mut donor = vec![0; BULK as usize * 2048];
    let mut original = donor.clone();
    for (i, chunk) in map.bits.chunks(BULK as usize).enumerate() {
        let start = i as u64 * BULK;
        tick(start)?;
        let n = chunk.len() * 2048;
        let d = &mut donor[..n];
        read(start * SECTOR, d).msg()?;
        if scrambled(d) {
            return Err("Protected DVD. Use a playable copy.".into());
        }
        map.file.seek(SeekFrom::Start(start * SECTOR)).msg()?;
        map.file.read_exact(&mut original[..n]).msg()?;
        for (j, known) in chunk.iter().enumerate() {
            let offset = j * 2048;
            if *known != 0 && original[offset..offset + 2048] != d[offset..offset + 2048] {
                return Err("Different recording. Existing recovery kept.".into());
            }
        }
    }
    Ok(())
}
fn load_layout(dir: &Path, root: &Path) -> R<(Value, Title)> {
    let layout = record(&dir.join("layout.json"))?;
    let mut parts = Vec::new();
    let video = if root.join("VIDEO_TS").is_dir() {
        root.join("VIDEO_TS")
    } else {
        root.to_path_buf()
    };
    for part in layout["parts"].as_array().ok_or("Missing DVD layout")? {
        let name = part[0].as_str().ok_or("Missing VOB")?;
        if !name.starts_with("VTS_")
            || !name.ends_with(".VOB")
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"_.".contains(&c))
        {
            return Err("Invalid DVD file".into());
        }
        let path = video.join(name);
        let start = part[1].as_u64().ok_or("Missing sector position")?;
        let bytes = part[2].as_u64().ok_or("Missing sector length")?;
        if !path.symlink_metadata().msg()?.is_file()
            || start % SECTOR != 0
            || bytes == 0
            || bytes % SECTOR != 0
            || start
                .checked_add(bytes)
                .is_none_or(|end| end > file_count(&path))
        {
            return Err("Different DVD layout".into());
        }
        parts.push(Span { path, start, bytes });
    }
    let title = Title {
        label: layout["label"].as_str().ok_or("No recovery title")?.into(),
        secs: layout["secs"].as_u64().ok_or("No duration")?,
        parts,
        ext: "vob".into(),
        manual: false,
        edition: None,
    };
    let key = layout["key"].as_str().ok_or("No original DVD")?;
    if layout["total"] != title.len() / SECTOR || layout["tag"] != fingerprint(&title, key)? {
        return Err("Different DVD layout. Choose the same edition.".into());
    }
    Ok((layout, title))
}
impl Job {
    pub fn can_repair(&self) -> bool {
        !self.active()
            && self.phase != "Saved"
            && self.local().join("recovery/layout.json").is_file()
    }
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn repair_from_folder(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        folder: &Path,
    ) -> R<()> {
        self.repair_from_folder_with_slot(tx, cfg, folder, None)
    }
    pub(super) fn repair_from_folder_with_slot(
        &mut self,
        tx: &Sender<Job>,
        cfg: &Config,
        folder: &Path,
        worker_slot: Option<(&Arc<JobScheduler>, &mut Option<JobPermit>)>,
    ) -> R<()> {
        cfg.validate()?;
        preflight(cfg, &self.name)?;
        let dir = self.local().join("recovery");
        let (layout, title) = load_layout(&dir, folder)?;
        if layout["queen"] != cfg.queen {
            return Err("Choose the original DVD processing mode".into());
        }
        let key = layout["key"].as_str().ok_or("Missing DVD identity")?;
        if self.drive.as_ref().is_some_and(|d| d.key != key) {
            return Err("Disc identity mismatch".into());
        }
        let tag = fingerprint(&title, key)?;
        let data = dir.join(&tag);
        let total = title.len() / SECTOR;
        if !data.join("map.json").is_file() {
            return Err("Recovery map unavailable".into());
        }
        self.event(
            tx,
            "Recovering",
            0.,
            "Comparing the second copy against all readable sectors",
        );
        let reader = self.drive.as_ref().map(reader_lock);
        let _guard = match reader.as_ref() {
            Some(lock) => Some(
                super::lock_reader_for_job(lock, &self.stop, worker_slot).map_err(|err| {
                    if err == "Drive worker interrupted" {
                        "Drive interrupted".into()
                    } else {
                        err
                    }
                })?,
            ),
            None => None,
        };
        let mut map = Map::open(&data, tag, total, || self.check())?;
        let mut last = Instant::now();
        compare_known(&mut map, &title, |at| {
            self.check()?;
            if last.elapsed().as_millis() > 500 {
                self.event(
                    tx,
                    "Recovering",
                    at as f32 / total as f32,
                    "Comparing the second DVD copy",
                );
                last = Instant::now();
            }
            Ok(())
        })?;
        let n = total - map.count;
        let mut read = from_segments(&title);
        let mut second = from_segments(&title);
        map.scan(
            |at, out| {
                read(at, out)?;
                let mut verify = vec![0; out.len()];
                second(at, &mut verify)?;
                if out != verify {
                    return Err(std::io::ErrorKind::InvalidInput.into());
                }
                Ok(())
            },
            |_, _| self.check(),
        )?;
        if map.count != total {
            return Err("Some replacement sectors were unreadable. Progress retained.".into());
        }
        drop(map);
        save(&dir.join("result.json"),&json!({"disc":key,"title":title.label,"sector_bytes":SECTOR,"total":total,"previously_read":total-n,"read":total,"missing_start_and_count":[]}).to_string())?;
        let src = data.join("recording.part");
        save(
            &dir.join("donor.json"),
            &json!({"matched":total-n,"filled":n,"total":total,"source":"matching DVD folder"})
                .to_string(),
        )?;
        crate::reliability::step(self, "donor_repair", "");
        if cfg.queen {
            let idx = record(&dir.join("queen.json"))?;
            if idx["identity"] != key {
                return Err("Title identity mismatch".into());
            }
            let q = format!(
                "{} {} {}",
                cfg.quality.rate(),
                cfg.quality.texture(),
                cfg.height
            );
            self.install_sectors(tx, &idx, &src, &q, title.len())?;
        } else {
            let p = self.local().join(format!("source-{}.vob", id()));
            copy_recovered(&src, &p, || self.check())?;
            self.ready = p;
            self.expected = title.secs;
            self.persist()?;
        }
        Ok(())
    }
    pub fn recovery_info(&self) -> R<Value> {
        let dir = self.local().join("recovery");
        let chapters = self.recovery_folder().join("Chapter gaps.json");
        if chapters.is_file() && !dir.join("result.json").exists() {
            return record(&chapters);
        }
        let report = record(&dir.join("result.json"))?;
        let total = report["total"]
            .as_u64()
            .filter(|v| *v > 0)
            .ok_or("No DVD sector count")?;
        let layout = record(&dir.join("layout.json"))?;
        let idx = record(&dir.join("queen.json")).unwrap_or(Value::Null);
        let duration = idx["expected_ms"]
            .as_u64()
            .unwrap_or_else(|| layout["secs"].as_u64().unwrap_or(0) * 1000);
        let mut gaps = Vec::new();
        for gap in report["missing_start_and_count"]
            .as_array()
            .ok_or("No gap list")?
            .iter()
            .take(128)
        {
            let start = gap[0].as_u64().ok_or("Missing start")?;
            let count = gap[1].as_u64().ok_or("Missing length")?;
            if start >= total || count > total - start {
                return Err("Invalid gap".into());
            }
            let ms = ((start as u128 * duration as u128) / total as u128) as u64;
            let chapter = idx["chapter_sectors"]
                .as_array()
                .filter(|marks| !marks.is_empty())
                .map(|marks| {
                    marks
                        .iter()
                        .filter(|m| m.as_u64().is_some_and(|v| v <= start))
                        .count()
                })
                .or_else(|| {
                    idx["start_ms"].as_array().map(|marks| {
                        marks
                            .iter()
                            .filter(|m| m.as_u64().is_some_and(|v| v <= ms))
                            .count()
                    })
                });
            let query = format!(
                "{} official movie clip scene {}",
                self.title(),
                chapter
                    .map(|v| format!("DVD chapter {v}"))
                    .unwrap_or_default()
            );
            gaps.push(json!({"first_sector":start,"sectors":count,"approximate_seconds":ms/1000,"approximate_chapter":chapter,"search_query":query}));
        }
        Ok(
            json!({"movie":self.title(),"read":report["read"],"total":total,"gaps":gaps,"verified":self.phase=="Saved","estimate":"Times are approximate because DVD bitrate varies. Compare the edition, frames and audio before using a candidate.","donor":record(&dir.join("donor.json")).ok()}),
        )
    }
    pub fn scene_search(&self) -> R<String> {
        let info = self.recovery_info()?;
        let q = info["gaps"][0]["search_query"]
            .as_str()
            .ok_or("No missing sector range")?;
        let query: String = q
            .bytes()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    (c as char).to_string()
                } else {
                    format!("%{c:02X}")
                }
            })
            .collect();
        Ok(format!("https://www.google.com/search?q={query}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn fixture() -> PathBuf {
        let p = std::env::temp_dir().join(format!("disc-rescue-{}", id()));
        fs::create_dir(&p).unwrap();
        p
    }
    fn good(at: u64, b: &mut [u8]) -> std::io::Result<()> {
        for (i, s) in b.chunks_mut(2048).enumerate() {
            s.fill(((at / 2048 + i as u64) % 247 + 1) as u8)
        }
        Ok(())
    }
    fn fault(at: u64, b: &mut [u8]) -> std::io::Result<()> {
        if (at..at + b.len() as u64).contains(&(521 * 2048)) {
            return Err(std::io::ErrorKind::Other.into());
        }
        good(at, b)
    }
    #[test]
    fn keeps_far_side_then_repairs_only_the_hole() {
        let dir = fixture();
        let open = || Map::open(&dir, "a".into(), 1200, || Ok(())).unwrap();
        let mut map = open();
        let mut passes = Vec::new();
        map.scan(fault, |_, p| {
            passes.push(p);
            Ok(())
        })
        .unwrap();
        assert!(passes.contains(&4));
        assert_eq!(map.count, 1199);
        assert_eq!(ranges(&map.bits), vec![[521, 1]]);
        assert_eq!(map.bits[1199], 1);
        drop(map);
        assert!(Map::open(&dir, "b".into(), 1200, || Ok(())).is_err());
        let mut map = open();
        let mut calls = 0;
        map.scan(
            |pos, b| {
                calls += 1;
                assert_eq!((pos, b.len()), (521 * 2048, 2048));
                good(pos, b)
            },
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(calls, 1);
        let mut original = vec![0; 1200 * 2048];
        good(0, &mut original).unwrap();
        assert_eq!(fs::read(dir.join("recording.part")).unwrap(), original);
        drop(map);
        let mut f = fs::OpenOptions::new()
            .write(true)
            .open(dir.join("recording.part"))
            .unwrap();
        f.write_all(&[9]).unwrap();
        drop(f);
        assert!(Map::open(&dir, "a".into(), 1200, || Ok(())).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn transient_fault_recovers_and_stop_is_resumable() {
        let dir = fixture();
        let mut map = Map::open(&dir, "a".into(), 1200, || Ok(())).unwrap();
        assert!(map
            .scan(good, |n, _| if n > 0 {
                Err("Stopped".into())
            } else {
                Ok(())
            })
            .is_err());
        drop(map);
        let mut map = Map::open(&dir, "a".into(), 1200, || Ok(())).unwrap();
        assert_eq!(map.count, 512);
        let mut failed = 0;
        map.scan(
            |at, b| {
                if failed < 3 && fault(at, b).is_err() {
                    failed += 1;
                    return Err(std::io::ErrorKind::Other.into());
                }
                good(at, b)
            },
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(failed, 3);
        assert_eq!(map.count, 1200);
        drop(map);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn bounded_errors_and_protected_sector_never_credited() {
        let dir = fixture();
        let mut map = Map::open(&dir, "x".into(), 256, || Ok(())).unwrap();
        map.scan(|_, _| Err(std::io::ErrorKind::Other.into()), |_, _| Ok(()))
            .unwrap();
        assert_eq!((map.errors, map.count), (MAX_ERRORS, 0));
        drop(map);
        let mut map = Map::open(&dir, "x".into(), 256, || Ok(())).unwrap();
        assert!(map
            .scan(
                |_, b| {
                    b[..4].copy_from_slice(&[0, 0, 1, 186]);
                    b[14..18].copy_from_slice(&[0, 0, 1, 224]);
                    b[20] = 48;
                    Ok(())
                },
                |_, _| Ok(())
            )
            .unwrap_err()
            .contains("Protected"));
        assert_eq!(map.count, 0);
        drop(map);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn donor_requires_all_intact_sectors_across_segments() {
        let dir = fixture();
        let mut original = vec![0; 1200 * 2048];
        good(0, &mut original).unwrap();
        let a = dir.join("VTS_01_1.VOB");
        let b = dir.join("VTS_01_2.VOB");
        fs::write(&a, &original[..600 * 2048]).unwrap();
        fs::write(&b, &original[600 * 2048..]).unwrap();
        let t = Title {
            label: "A".into(),
            secs: 1,
            parts: vec![
                Span {
                    path: a,
                    start: 0,
                    bytes: 600 * 2048,
                },
                Span {
                    path: b.clone(),
                    start: 0,
                    bytes: 600 * 2048,
                },
            ],
            ext: "vob".into(),
            manual: false,
            edition: None,
        };
        let mut map = Map::open(&dir, "x".into(), 1200, || Ok(())).unwrap();
        map.scan(fault, |_, _| Ok(())).unwrap();
        fs::write(&b, vec![9; 600 * 2048]).unwrap();
        assert!(compare_known(&mut map, &t, |_| Ok(())).is_err());
        assert_eq!(map.bits[521], 0);
        fs::write(&b, &original[600 * 2048..]).unwrap();
        compare_known(&mut map, &t, |_| Ok(())).unwrap();
        map.scan(from_segments(&t), |_, _| Ok(())).unwrap();
        assert_eq!(fs::read(dir.join("recording.part")).unwrap(), original);
        drop(map);
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    #[ignore = "Requires isolated DISC_LIBRARY_DATA and DISC_DAMAGED_SAMPLE"]
    fn real_video_damaged_and_recovered() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        let dir = home().join(id());
        fs::create_dir_all(&dir).unwrap();
        let sample = PathBuf::from(std::env::var_os("DISC_DAMAGED_SAMPLE").unwrap());

        let mut j = Job::new(dir.clone(), None);
        j.name = "Demo & test".into();
        fs::create_dir_all(j.local()).unwrap();
        let (tx, _rx) = std::sync::mpsc::channel();
        let file = dir.join("VTS_01_1.VOB");
        let mut bytes = fs::read(&sample).unwrap();
        let total = bytes.len() as u64 / 2048;
        assert!(total >= 40);
        bytes.truncate(total as usize * 2048);
        fs::write(&file, &bytes).unwrap();
        fs::write(dir.join("VTS_01_0.IFO"), "Index").unwrap();
        let t = Title {
            parts: vec![Span {
                path: file.clone(),
                start: 0,
                bytes: total * 2048,
            }],
            ext: "vob".into(),
            secs: 2,
            label: "Title".into(),
            manual: false,
            edition: None,
        };
        let key = "folder";
        let tag = fingerprint(&t, key).unwrap();
        let root = j.local().join("recovery");
        let data = root.join(&tag);
        let mut map = Map::open(&data, tag.clone(), total, || Ok(())).unwrap();
        let mut read = from_segments(&t);
        map.scan(
            |pos, b| {
                if (pos..pos + b.len() as u64).contains(&(total / 2 * 2048)) {
                    return Err(std::io::ErrorKind::Other.into());
                }
                read(pos, b)
            },
            |_, _| Ok(()),
        )
        .unwrap();
        assert_eq!(map.count, total - 1);
        drop(map);
        save(&root.join("layout.json"),&json!({"key":key,"tag":tag,"parts":[["VTS_01_1.VOB",0,total*2048]],"label":"Title","secs":2,"total":total,"queen":false}).to_string()).unwrap();
        save(
            &root.join("result.json"),
            &json!({"read":total-1,"total":total,"missing_start_and_count":[[total/2,1]]})
                .to_string(),
        )
        .unwrap();
        assert!(j.scene_search().unwrap().contains("Demo%20%26%20test"));
        let res: R<()> = j.salvage(
            &tx,
            &data.join("recording.part"),
            "One gap",
            Some(48512),
        );
        assert!(
            res.unwrap_err().contains("Review copy"),
            "{}",
            fs::read_to_string(j.local().join("salvage.log")).unwrap_or_default()
        );
        j.phase = "Attention".into();
        let review = j.recovery_preview().unwrap();
        assert!(decodes_picture_and_sound(&review));
        assert!(!j.local().join("complete").exists());
        assert!(j.saved.as_os_str().is_empty());
        let cfg = Config {
            dest: dir.display().to_string(),
            queen: false,
            ..Config::load()
        };
        j.repair_from_folder(&tx, &cfg, &dir).unwrap();
        assert_eq!(fs::read(&j.ready).unwrap(), bytes);
        let mut q = record(&sample.parent().unwrap().join("queen.json")).unwrap();
        let mut idx = q["selection"].clone();
        idx["sectors"] = json!(total);
        idx["expected_ms"] = json!(1500);
        idx["start_ms"] = json!([0]);
        idx["chapter_count"] = json!(1);
        let result = j
            .install_sectors(
                &tx,
                &idx,
                &j.ready.clone(),
                "maximum balanced 1080",
                bytes.len() as u64,
            )
            .unwrap();
        verify_sector_bytes(&result).unwrap();
        q["selection"] = record(&result.join("selection.json")).unwrap();
        save(&result.join("queen.json"), &q.to_string()).unwrap();
        save(
            &result.join("quality.txt"),
            &format!(
                "{} {} {}",
                q["bitrate"].as_str().unwrap(),
                q["cleanup"].as_str().unwrap(),
                q["height"]
            ),
        )
        .unwrap();
        crate::planner::render(&result).unwrap();
        crate::planner::verify(&result, "Recovered sample").unwrap();
        assert!(decodes_picture_and_sound(&result.join("verified.mp4")));
        fs::write(result.join("feature.mpg"), vec![0; bytes.len()]).unwrap();
        assert!(verify_sector_bytes(&result).is_err());
    }
    fn decodes_picture_and_sound(path: &Path) -> bool {
        use crate::media_pipeline::{aac_lc, ac3, h264, mp4};
        let tracks = mp4::read_tracks(path).unwrap();
        let mut file = fs::File::open(path).unwrap();
        let mut pictures = 0;
        let mut samples = 0;
        for track in tracks {
            let packets = (0..track.sizes.len())
                .map(|i| mp4::read_sample(&mut file, &track, i).unwrap())
                .collect::<Vec<_>>();
            if track.is_video() {
                let mut decoder = h264::BaselineH264Decoder::from_avcc(&track.avcc_record).unwrap();
                for packet in packets {
                    let frame = decoder.decode_avcc_sample(&packet).unwrap();
                    assert_eq!(frame.y.len(), frame.width * frame.height);
                    pictures += 1;
                }
            } else if track.is_audio() {
                let pcm = match track.codec.as_str() {
                    "mp4a" => aac_lc::decode_audio_with_rate(
                        &packets, usize::from(track.channels), track.sample_rate,
                    ).unwrap(),
                    "ac-3" => {
                        let mut decoder = ac3::Ac3StreamDecoder::new();
                        let mut pcm = Vec::new();
                        for packet in packets {
                            decoder.decode_chunk(&packet, &mut pcm).unwrap();
                        }
                        pcm
                    }
                    other => panic!("unexpected recovery audio {other}"),
                };
                assert!(pcm.iter().all(|s| s.is_finite()));
                samples += pcm.len();
            }
        }
        pictures > 0 && samples > 0
    }
}

// Read-only, opt-in discovery. No files, paths, prompts or movie data travel
// through the search connection. Returned links are never fetched or executed.
fn scene_candidates(peer: &crate::net::Client, info: &Value) -> R<Value> {
    let hello=peer.rpc("initialize",json!({"protocolVersion":"2025-03-26","clientInfo":{"name":"Disc Library","version":crate::net::VERSION},"capabilities":{}}))?;
    if hello["capabilities"]["tools"].is_null() {
        return Err("Search peer has no tools".into());
    }
    peer.rpc("notifications/initialized", json!({}))?;
    let list = peer.rpc("tools/list", json!({}))?;
    let tools = list["tools"].as_array().ok_or("Missing search tools")?;
    let name = ["web_search", "search_web", "brave_web_search", "search"]
        .into_iter()
        .find(|name| {
            tools.iter().any(|t| {
                t["name"] == *name && t["inputSchema"]["properties"]["query"]["type"] == "string"
            })
        })
        .ok_or("Missing web search tool")?;
    let mut searches = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for gap in info["gaps"].as_array().ok_or("No gaps")? {
        let q = gap["search_query"].as_str().ok_or("Missing search query")?;
        if !seen.insert(q) {
            continue;
        }
        let reply = peer.rpc("tools/call", json!({"name":name,"arguments":{"query":q}}))?;
        if reply["isError"] == true {
            return Err("Search failed".into());
        }
        let mut links = std::collections::BTreeSet::new();
        fn collect(v: &Value, links: &mut std::collections::BTreeSet<String>) {
            if links.len() >= 8 {
                return;
            }
            match v {
                Value::String(s) => {
                    for word in s.split(|c: char| c.is_whitespace() || "\"'<>[](){}\\".contains(c))
                    {
                        let url = word.trim_end_matches([',', '.', ':']);
                        if let Some(host) = url
                            .strip_prefix("https://")
                            .and_then(|v| v.split('/').next())
                        {
                            if host.contains('.')
                                && host
                                    .bytes()
                                    .all(|c| c.is_ascii_alphanumeric() || b".-".contains(&c))
                                && url.len() <= 1500
                                && !url.chars().any(char::is_control)
                            {
                                links.insert(url.into());
                                if links.len() >= 8 {
                                    break;
                                }
                            }
                        }
                    }
                }
                Value::Array(a) => {
                    for x in a {
                        collect(x, links)
                    }
                }
                Value::Object(o) => {
                    for x in o.values() {
                        collect(x, links)
                    }
                }
                _ => {}
            }
        }
        collect(&reply["structuredContent"], &mut links);
        collect(&reply["content"], &mut links);
        searches.push(json!({"query":q,"unverified_links":links}));
        if searches.len() == 3 {
            break;
        }
    }
    Ok(json!({"searches":searches,"automatic_insertion":false}))
}
impl Job {
    pub(super) fn look_for_scenes(&mut self, tx: &Sender<Job>, dir: &Path) -> R<()> {
        let Ok(info) = self.recovery_info() else {
            return Ok(());
        };
        if info["gaps"].as_array().is_none_or(|a| a.is_empty()) {
            return Ok(());
        }
        save(
            &dir.join("Scenes.json"),
            &serde_json::to_string_pretty(&info).map_err(|e| e.to_string())?,
        )?;
        let resolved_sp = crate::overrides::resolve_search_peer(&home(), &Config::load().extra).value;
        let path = if resolved_sp.is_empty() { home().join("search.peer") } else { PathBuf::from(resolved_sp) };
        if !path.is_file() {
            return Ok(());
        }
        self.event(
            tx,
            "Recovering",
            0.,
            "Looking for official clips using the configured search service",
        );
        let (send, reply) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let result = crate::net::Client::load(&path).and_then(|p| scene_candidates(&p, &info));
            let _ = send.send(result);
        });
        let started = Instant::now();
        let results = loop {
            self.check()?;
            match reply.recv_timeout(Duration::from_millis(300)) {
                Ok(Ok(v)) => break v,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                    if started.elapsed().as_secs() < 25 =>
                {
                    continue
                }
                _ => break json!({"error":"Search unavailable. Use Copy search link in Details."}),
            }
        };
        save(
            &dir.join("Search results.json"),
            &serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?,
        )?;
        Ok(())
    }
}
#[cfg(test)]
#[test]
fn search_results_stay_separate_and_queries_are_bounded() {
    use std::net::TcpListener;
    let socket = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = socket.local_addr().unwrap();
    let dir = tests::fixture();
    let path = dir.join("search.peer");
    fs::write(&path, format!("{addr}\n{}\n", "a".repeat(64))).unwrap();
    let peer = crate::net::Client::load(&path).unwrap();
    let server = std::thread::spawn(move || {
        for i in 0..4 {
            let (mut conn, _) = socket.accept().unwrap();
            let mut data = vec![];
            let mut b = [0u8; 1];
            while !data.ends_with(b"\r\n\r\n") {
                conn.read_exact(&mut b).unwrap();
                data.push(b[0]);
            }
            let n = String::from_utf8(data)
                .unwrap()
                .lines()
                .find_map(|s| s.strip_prefix("Content-Length: "))
                .unwrap()
                .parse::<usize>()
                .unwrap();
            let mut body = vec![0; n];
            conn.read_exact(&mut body).unwrap();
            let req: Value = serde_json::from_slice(&body).unwrap();
            let result = match i {
                0 => json!({"capabilities":{"tools":{}}}),
                1 => Value::Null,
                2 => {
                    json!({"tools":[{"name":"web_search","inputSchema":{"properties":{"query":{"type":"string"}}}}]})
                }
                _ => {
                    assert_eq!(
                        req["params"],
                        json!({"name":"web_search","arguments":{"query":"Demo official clip"}})
                    );
                    json!({"content":[{"type":"text","text":"[Clip](https://example.org/scene) file:///tmp/not-a-link"}]})
                }
            };
            let answer = json!({"jsonrpc":"2.0","id":1,"result":result}).to_string();
            write!(
                conn,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                answer.len()
            )
            .unwrap();
        }
    });
    let item = json!({"search_query":"Demo official clip","private":"not transmitted"});
    let value = scene_candidates(&peer, &json!({"gaps":[item,item]})).unwrap();
    server.join().unwrap();
    assert_eq!(
        value["searches"][0]["unverified_links"],
        json!(["https://example.org/scene"])
    );
    assert_eq!(value["automatic_insertion"], false);
    fs::remove_dir_all(dir).unwrap();
}
