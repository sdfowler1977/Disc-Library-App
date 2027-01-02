//! Stage both exports before replacing either path. Only the first file
//! needs a rollback link, since the last rename is the commit point.
use super::{check, mp4, R};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

pub(super) struct Stage<'a> {
    pub path: PathBuf,
    pub target: &'a Path,
}

impl<'a> Stage<'a> {
    pub fn open(target: &'a Path) -> R<(Self, File)> {
        let (path, file) = mp4::open_unique_scratch_file(target, "analysis")?;
        Ok((Self { path, target }, file))
    }

    fn publish(&self, overwrite: bool) -> R<()> {
        if overwrite {
            fs::rename(&self.path, self.target)
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&self.path, self.target)
        }
        .map_err(|e| format!("Cannot publish {}: {e}", self.target.display()))
    }
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(super) fn validate(source: &Path, targets: &[&Path], overwrite: bool) -> R<()> {
    let mut names = vec![source.canonicalize().map_err(|e| e.to_string())?];
    for target in targets {
        let parent = target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let name = target.file_name().ok_or("Expected an output file name")?;
        fs::create_dir_all(parent).map_err(|e| format!("Cannot open output folder: {e}"))?;
        let resolved = parent.canonicalize().map_err(|e| e.to_string())?.join(name);
        if names.iter().any(|p| {
            p == &resolved
                || disc_os_ffi::fs::same_file_identity(p, target)
                || (cfg!(windows)
                    && p.to_string_lossy()
                        .eq_ignore_ascii_case(&resolved.to_string_lossy()))
        }) {
            return Err("Source, preview and report paths must be distinct".into());
        }
        names.push(resolved);
        match fs::symlink_metadata(target) {
            Ok(m) if !m.is_file() => {
                return Err(format!("{} is not a regular output file", target.display()))
            }
            Ok(_) if !overwrite => return Err(format!("{} already exists", target.display())),
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("Cannot inspect {}: {e}", target.display())),
        }
    }
    Ok(())
}

pub(super) fn commit(stages: &[Stage<'_>], overwrite: bool, cancelled: &dyn Fn() -> bool) -> R<()> {
    check(cancelled)?;
    let [first, second] = stages else {
        return match stages {
            [] => Ok(()),
            [one] => one.publish(overwrite),
            _ => Err("Unexpected analysis outputs".into()),
        };
    };
    let backup = first.path.with_extension("previous");
    let saved = overwrite && first.target.try_exists().map_err(|e| e.to_string())?;
    if saved {
        fs::hard_link(first.target, &backup)
            .map_err(|e| format!("Cannot protect the existing preview: {e}"))?;
    }
    if let Err(e) = first.publish(overwrite) {
        if saved {
            let _ = fs::remove_file(backup);
        }
        return Err(e);
    }
    if let Err(error) = check(cancelled).and_then(|()| second.publish(overwrite)) {
        let rollback = if saved {
            fs::rename(&backup, first.target)
        } else {
            fs::remove_file(first.target)
        };
        rollback
            .map_err(|e| format!("{error}. Could not restore {}: {e}", first.target.display()))?;
        return Err(error);
    }
    if saved {
        let _ = fs::remove_file(backup);
    }
    Ok(())
}

