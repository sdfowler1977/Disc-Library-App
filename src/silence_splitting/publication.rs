//! Prepare the complete set before changing any target. A failed or cancelled
//! publish unwinds in reverse order, including the currently replaced file.
use super::{io, R};
use std::fs::{self, File};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        // Only staged media belong here. A failed restore must leave its
        // original recoverable, so never recursively remove this directory.
        let _ = fs::remove_dir(&self.0);
    }
}

struct Item {
    temp: PathBuf,
    target: PathBuf,
    backup: PathBuf,
    replaced: bool,
    installed: bool,
}

impl Drop for Item {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.temp);
    }
}

fn target_exists(source: &Path, target: &Path, overwrite: bool) -> R<bool> {
    match fs::symlink_metadata(target) {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(io(e)),
        Ok(meta) if !meta.is_file() => {
            Err(format!("Not a regular output file: {}", target.display()))
        }
        Ok(_) if !overwrite => Err(format!("Output already exists: {}", target.display())),
        Ok(_) if target.canonicalize().map_err(io)? == source => {
            Err("Output cannot replace the source".into())
        }
        Ok(_) => Ok(true),
    }
}

fn install(item: &Item) -> R<()> {
    // An exclusive link cannot overwrite a file created after preflight.
    match fs::hard_link(&item.temp, &item.target) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => Err(io(e)),
        Err(_) => {
            let mut from = File::open(&item.temp).map_err(io)?;
            let mut to = File::create_new(&item.target).map_err(io)?;
            if let Err(e) = std::io::copy(&mut from, &mut to).and_then(|_| to.sync_all()) {
                drop(to);
                fs::remove_file(&item.target).map_err(io)?;
                return Err(io(e));
            }
            Ok(())
        }
    }
}

fn commit(source: &Path, items: &mut [Item], overwrite: bool, check: &impl Fn() -> R<()>) -> R<()> {
    let result = (|| {
        for item in items.iter_mut() {
            check()?;
            if target_exists(source, &item.target, overwrite)? {
                fs::rename(&item.target, &item.backup).map_err(io)?;
                item.replaced = true;
            }
            install(item)?;
            item.installed = true;
        }
        check()
    })();
    if let Err(mut error) = result {
        for item in items.iter().rev() {
            if item.installed {
                if let Err(e) = fs::remove_file(&item.target) {
                    error.push_str(&format!("; cannot remove {}: {e}", item.target.display()));
                }
            }
            if item.replaced {
                if let Err(e) = fs::rename(&item.backup, &item.target) {
                    error.push_str(&format!(
                        "; original retained at {}: {e}",
                        item.backup.display()
                    ));
                }
            }
        }
        return Err(error);
    }
    for item in items.iter().filter(|i| i.replaced) {
        let _ = fs::remove_file(&item.backup);
    }
    Ok(())
}

pub(super) fn publish(
    source: &Path,
    targets: &[PathBuf],
    overwrite: bool,
    check: impl Fn() -> R<()>,
    write: impl Fn(usize, &Path, File) -> R<()>,
) -> R<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let source = source.canonicalize().map_err(io)?;
    let parent = targets
        .first()
        .and_then(|p| p.parent())
        .ok_or("Missing output path")?;
    check()?;
    for target in targets {
        target_exists(&source, target, overwrite)?;
    }
    fs::create_dir_all(parent).map_err(io)?;
    let stage = loop {
        let dir = parent.join(format!(
            ".silence-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        match fs::create_dir(&dir) {
            Ok(()) => break Stage(dir),
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(e)),
        }
    };
    let mut items = Vec::new();
    for (i, target) in targets.iter().enumerate() {
        check()?;
        let item = Item {
            temp: stage.0.join(format!("segment-{i}")),
            target: target.clone(),
            backup: stage.0.join(format!("original-{i}")),
            replaced: false,
            installed: false,
        };
        let file = File::create_new(&item.temp).map_err(io)?;
        let sync = file.try_clone().map_err(io)?;
        write(i, &item.temp, file)?;
        sync.sync_all().map_err(io)?;
        items.push(item);
    }
    commit(&source, &mut items, overwrite, &check)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn silence_splitting_cancel_after_first_install_restores_every_original() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("silence-transaction");
        let source = dir.path.join("source");
        fs::write(&source, b"source").unwrap();
        let outputs = [dir.path.join("first"), dir.path.join("second")];
        for p in &outputs {
            fs::write(p, b"before").unwrap();
        }
        let result = publish(
            &source,
            &outputs,
            true,
            || {
                if fs::read(&outputs[0]).unwrap() == b"after" {
                    Err("Cancelled".into())
                } else {
                    Ok(())
                }
            },
            |_, _, mut file| file.write_all(b"after").map_err(io),
        );
        assert_eq!(result.unwrap_err(), "Cancelled");
        for p in &outputs {
            assert_eq!(fs::read(p).unwrap(), b"before");
        }
        assert_eq!(fs::read_dir(&dir.path).unwrap().count(), 3);
    }
}
