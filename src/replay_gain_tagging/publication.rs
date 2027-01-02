//! One album is one transaction. Stage every member before publishing any.
//! A sibling hard link retains each prior file until the last rename succeeds.
use super::{check, AtomicBool, R};
use sha2::{Digest, Sha256};
use std::fs::{self, File, Metadata};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};

static COMMIT: Mutex<()> = Mutex::new(());
static SERIAL: AtomicU64 = AtomicU64::new(0);

fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileId(u64, u64);

pub(super) struct Snapshot {
    meta: Metadata,
    id: FileId,
    digest: [u8; 32],
}

impl Snapshot {
    pub(super) fn len(&self) -> u64 {
        self.meta.len()
    }

    pub(super) fn same_identity(&self, other: &Self) -> bool {
        self.id == other.id
    }

    fn same_file(&self, other: &Self) -> bool {
        self.id == other.id
            && self.meta.len() == other.meta.len()
            && self.meta.modified().ok() == other.meta.modified().ok()
            && self.digest == other.digest
    }
}

fn digest_file(file: &mut File, path: &Path) -> R<[u8; 32]> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize().into())
}

fn inspect(path: &Path, non_regular_error: &str) -> R<Option<Snapshot>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    if !meta.is_file() {
        return Err(format!("{non_regular_error}: {}", path.display()));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let mut file = match File::open(path) {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let open_meta = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !open_meta.is_file() {
            return Err(format!("{non_regular_error}: {}", path.display()));
        }
        if open_meta.dev() != meta.dev() || open_meta.ino() != meta.ino() {
            return Err(format!("File changed during inspection: {}", path.display()));
        }
        let digest = digest_file(&mut file, path)?;
        let id = FileId(open_meta.dev(), open_meta.ino());
        Ok(Some(Snapshot {
            meta: open_meta,
            id,
            digest,
        }))
    }
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        const SHARE_ALL: u32 = 0x0000_0001 | 0x0000_0002 | 0x0000_0004;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        let mut file = match OpenOptions::new()
            .read(true)
            .share_mode(SHARE_ALL)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)
        {
            Ok(file) => file,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let open_meta = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if !open_meta.is_file() || (open_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        {
            return Err(format!("{non_regular_error}: {}", path.display()));
        }
        let (volume, index) = disc_os_ffi::fs::file_identity(&file)
            .ok_or_else(|| format!("Cannot identify file: {}", path.display()))?;
        let digest = digest_file(&mut file, path)?;
        Ok(Some(Snapshot {
            meta: open_meta,
            id: FileId(u64::from(volume), index),
            digest,
        }))
    }
    #[cfg(not(any(unix, windows)))]
    {
        Err(format!(
            "File identity is unsupported on this platform: {}",
            path.display()
        ))
    }
}

pub(super) fn source(path: &Path) -> R<Snapshot> {
    let Some(snap) = inspect(path, "Expected a nonempty regular audio file")? else {
        return Err(format!(
            "{}: {}",
            path.display(),
            std::io::Error::from(ErrorKind::NotFound)
        ));
    };
    if snap.len() == 0 {
        return Err(format!(
            "Expected a nonempty regular audio file: {}",
            path.display()
        ));
    }
    Ok(snap)
}

pub(super) fn unchanged(path: &Path, before: &Snapshot) -> R<()> {
    if !inspect(path, "Expected a regular file")
        .ok()
        .flatten()
        .is_some_and(|now| now.same_file(before))
    {
        return Err(format!("File changed during analysis: {}", path.display()));
    }
    Ok(())
}

fn existing(path: &Path) -> R<Option<Snapshot>> {
    inspect(path, "Expected a regular output file")
}

pub(super) struct Stage {
    target: PathBuf,
    prior: Option<Snapshot>,
    dir: PathBuf,
    published: bool,
    retain_prior: bool,
}

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.dir.join("pending"));
        if !self.retain_prior {
            let _ = fs::remove_file(self.dir.join("prior"));
        }
        let _ = fs::remove_dir(&self.dir);
    }
}

impl Stage {
    pub fn new(
        target: &Path,
        sources: &[(PathBuf, Snapshot)],
        staged: &[Stage],
        overwrite: bool,
        in_place: bool,
    ) -> R<Self> {
        let root = parent(target);
        fs::create_dir_all(root).map_err(|e| format!("{}: {e}", root.display()))?;
        let file = target.file_name().ok_or("Expected an output filename")?;
        let target = root.canonicalize().map_err(|e| e.to_string())?.join(file);
        let prior = existing(&target)?;
        if staged.iter().any(|s| {
            s.target == target
                || s.prior
                    .as_ref()
                    .zip(prior.as_ref())
                    .is_some_and(|(a, b)| a.same_identity(b))
        }) {
            return Err(format!("Duplicate album output: {}", target.display()));
        }
        if let Some(old) = &prior {
            if !in_place && !overwrite {
                return Err(format!("Output already exists: {}", target.display()));
            }
            if !in_place
                && sources
                    .iter()
                    .any(|(p, m)| p == &target || old.same_identity(m))
            {
                return Err("An output aliases a source. Use in_place for source edits".into());
            }
            if in_place && !old.same_file(&sources[staged.len()].1) {
                return Err("Source changed before staging".into());
            }
        } else if in_place {
            return Err("Source disappeared before staging".into());
        }
        let dir = loop {
            let id = SERIAL.fetch_add(1, Ordering::Relaxed);
            let dir = parent(&target).join(format!(".gain-{}-{id}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("{}: {e}", target.display())),
            }
        };
        Ok(Self {
            target,
            prior,
            dir,
            published: false,
            retain_prior: false,
        })
    }

    pub fn write(&self, data: &[u8], cancel: &AtomicBool) -> R<()> {
        let mut file = File::create_new(self.dir.join("pending")).map_err(|e| e.to_string())?;
        for part in data.chunks(64 * 1024) {
            check(cancel)?;
            file.write_all(part).map_err(|e| e.to_string())?;
        }
        if let Some(prior) = &self.prior {
            file.set_permissions(prior.meta.permissions())
                .map_err(|e| e.to_string())?;
        }
        file.sync_all().map_err(|e| e.to_string())
    }

    fn publish(&mut self) -> R<()> {
        let pending = self.dir.join("pending");
        if let Some(prior) = &self.prior {
            if !existing(&self.target)?.is_some_and(|m| prior.same_file(&m)) {
                return Err(format!(
                    "Output changed during processing: {}",
                    self.target.display()
                ));
            }
            let backup = self.dir.join("prior");
            fs::hard_link(&self.target, &backup).map_err(|e| e.to_string())?;
            unchanged(&backup, prior)?;
            fs::rename(pending, &self.target).map_err(|e| e.to_string())?;
        } else {
            // No replace, even when another process claimed the path after staging.
            fs::hard_link(pending, &self.target).map_err(|e| e.to_string())?;
        }
        self.published = true;
        Ok(())
    }

    fn rollback(&mut self) -> std::io::Result<()> {
        if self.prior.is_some() {
            self.retain_prior = true;
            fs::rename(self.dir.join("prior"), &self.target)?;
            self.retain_prior = false;
        } else {
            fs::remove_file(&self.target)?;
        }
        self.published = false;
        Ok(())
    }
}

pub(super) fn commit(stages: &mut [Stage], cancel: &AtomicBool) -> R<()> {
    let _lock = COMMIT.lock().unwrap_or_else(|e| e.into_inner());
    let result = stages
        .iter_mut()
        .try_for_each(|stage| {
            check(cancel)?;
            stage
                .publish()
                .map_err(|e| format!("{}: {e}", stage.target.display()))
        })
        .and_then(|_| check(cancel));
    if let Err(mut error) = result {
        for stage in stages.iter_mut().rev().filter(|s| s.published) {
            if let Err(e) = stage.rollback() {
                error.push_str(&format!(
                    ". Restore {} from {}: {e}",
                    stage.target.display(),
                    stage.dir.display()
                ));
            }
        }
        return Err(error);
    }
    Ok(())
}
