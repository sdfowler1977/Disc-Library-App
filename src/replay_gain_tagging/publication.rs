//! One album is one transaction. Stage every member before publishing any.
//! A sibling hard link retains each prior file until the last rename succeeds.
use super::{check, AtomicBool, R};
use std::fs::{self, File, Metadata};
use std::io::{ErrorKind, Write};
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

fn identity(a: &Metadata, b: &Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        a.dev() == b.dev() && a.ino() == b.ino()
    }
    #[cfg(not(unix))]
    {
        a.created().ok() == b.created().ok()
    }
}

fn same(a: &Metadata, b: &Metadata) -> bool {
    identity(a, b) && a.len() == b.len() && a.modified().ok() == b.modified().ok()
}

pub(super) fn unchanged(path: &Path, before: &Metadata) -> R<()> {
    if !path.metadata().is_ok_and(|now| same(&now, before)) {
        return Err(format!("File changed during analysis: {}", path.display()));
    }
    Ok(())
}

fn existing(path: &Path) -> R<Option<Metadata>> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_file() => Ok(Some(meta)),
        Ok(_) => Err(format!(
            "Expected a regular output file: {}",
            path.display()
        )),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

pub(super) struct Stage {
    target: PathBuf,
    prior: Option<Metadata>,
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
        sources: &[(PathBuf, Metadata)],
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
                    .is_some_and(|(a, b)| identity(a, b))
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
                    .any(|(p, m)| p == &target || identity(old, m))
            {
                return Err("An output aliases a source. Use in_place for source edits".into());
            }
            if in_place && !same(old, &sources[staged.len()].1) {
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
        if let Some(meta) = &self.prior {
            file.set_permissions(meta.permissions())
                .map_err(|e| e.to_string())?;
        }
        file.sync_all().map_err(|e| e.to_string())
    }

    fn publish(&mut self) -> R<()> {
        let pending = self.dir.join("pending");
        if let Some(prior) = &self.prior {
            if !existing(&self.target)?.is_some_and(|m| same(prior, &m)) {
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
