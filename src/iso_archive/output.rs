//! Writing the archive outputs without losing anything and without writing
//! where the caller did not ask for.
//!
//! Every output is written to a staging file beside its final name and moved
//! into place with a rename, so a run that stops half way leaves no half
//! written output behind. An existing output is refused unless the caller
//! names a policy that allows replacing it, and a name that already exists
//! is never written through when the policy is to replace it.

use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};

/// What the archive does with an output that already exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverwritePolicy {
    /// Refuse to touch an existing output.
    Refuse,
    /// Replace an existing output with the new one.
    Replace,
    /// Write beside an existing output under a name that is free.
    Unique,
}

impl OverwritePolicy {
    /// Every policy name the archive accepts.
    pub const NAMES: &'static [&'static str] = &["refuse", "replace", "unique"];

    /// The name of this policy.
    pub fn name(self) -> &'static str {
        match self {
            OverwritePolicy::Refuse => "refuse",
            OverwritePolicy::Replace => "replace",
            OverwritePolicy::Unique => "unique",
        }
    }

    /// Parse a policy name.
    pub fn parse(name: &str) -> Option<OverwritePolicy> {
        match name.trim().to_ascii_lowercase().as_str() {
            "refuse" | "no" | "keep" => Some(OverwritePolicy::Refuse),
            "replace" | "overwrite" | "yes" => Some(OverwritePolicy::Replace),
            "unique" | "suffix" => Some(OverwritePolicy::Unique),
            _ => None,
        }
    }
}

/// The suffix of a staging file.
const STAGING_SUFFIX: &str = "partial";

/// Refuse a path that reaches outside the place it was meant to stay.
pub fn reject_path_traversal(path: &Path, label: &str) -> Result<(), String> {
    crate::disc_mastering::cdda::reject_path_traversal(path, label)
}

/// Refuse a path whose name is empty or whose parent is not a directory.
pub fn reject_existing_output(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("The output path is empty".to_owned());
    }
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "The output path is a link and is not written through: {}",
                    path.display()
                ));
            }
            Err(format!("The output already exists: {}", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("Cannot inspect {}: {error}", path.display())),
    }
}

/// The path an output is written to under a policy.
pub fn resolve_output_path(path: &Path, policy: OverwritePolicy) -> Result<PathBuf, String> {
    reject_path_traversal(path, "output")?;
    match policy {
        OverwritePolicy::Refuse => {
            reject_existing_output(path)?;
            Ok(path.to_path_buf())
        }
        OverwritePolicy::Replace => {
            if let Ok(metadata) = fs::symlink_metadata(path) {
                if metadata.file_type().is_symlink() {
                    return Err(format!(
                        "The output path is a link and is not written through: {}",
                        path.display()
                    ));
                }
            }
            Ok(path.to_path_buf())
        }
        OverwritePolicy::Unique => {
            if fs::symlink_metadata(path).is_err() {
                return Ok(path.to_path_buf());
            }
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let stem = path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("output")
                .to_owned();
            let extension = path.extension().and_then(|extension| extension.to_str());
            for index in 1u64.. {
                let name = match extension {
                    Some(extension) => format!("{stem}-{index}.{extension}"),
                    None => format!("{stem}-{index}"),
                };
                let candidate = parent.join(name);
                if fs::symlink_metadata(&candidate).is_err() {
                    return Ok(candidate);
                }
            }
            unreachable!("the search for a free name never ends")
        }
    }
}

/// The staging path an output is written to.
pub fn staging_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("output")
        .to_owned();
    name.push('.');
    name.push_str(STAGING_SUFFIX);
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

/// Create the directory an output is written into, refusing a link on the way.
pub fn ensure_directory(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    let mut built = PathBuf::new();
    for component in path.components() {
        built.push(component);
        if built.as_os_str().is_empty() {
            continue;
        }
        match fs::symlink_metadata(&built) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(format!(
                        "The output directory is reached through a link: {}",
                        built.display()
                    ));
                }
                if !metadata.is_dir() {
                    return Err(format!(
                        "The output directory is not a directory: {}",
                        built.display()
                    ));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&built)
                    .map_err(|error| format!("Cannot create {}: {error}", built.display()))?;
            }
            Err(error) => {
                return Err(format!("Cannot inspect {}: {error}", built.display()));
            }
        }
    }
    Ok(())
}

/// Write a file through a staging file and move it into place.
pub fn write_atomic<F>(path: &Path, write: F) -> Result<(), String>
where
    F: FnOnce(&mut File) -> std::io::Result<()>,
{
    let staging = staging_path(path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            ensure_directory(parent)?;
        }
    }
    let result = (|| -> Result<(), String> {
        let mut file = File::create(&staging)
            .map_err(|error| format!("Cannot create {}: {error}", staging.display()))?;
        write(&mut file).map_err(|error| format!("Cannot write {}: {error}", staging.display()))?;
        file.flush()
            .map_err(|error| format!("Cannot flush {}: {error}", staging.display()))?;
        file.sync_all()
            .map_err(|error| format!("Cannot sync {}: {error}", staging.display()))?;
        drop(file);
        fs::rename(&staging, path).map_err(|error| {
            format!(
                "Cannot move {} into place at {}: {error}",
                staging.display(),
                path.display()
            )
        })
    })();
    if result.is_err() {
        let _ = fs::remove_file(&staging);
    }
    result
}

/// Write a complete buffer to a file through a staging file.
pub fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    write_atomic(path, |file| file.write_all(bytes))
}

/// The path a name inside a destination directory takes.
///
/// A name that reaches out of the destination is refused, and a name that
/// names a link inside the destination is refused too.
pub fn resolve_destination(destination: &Path, name: &str) -> Result<PathBuf, String> {
    let relative = Path::new(name);
    for component in relative.components() {
        match component {
            Component::ParentDir => {
                return Err(format!("The name reaches out of the destination: {name}"))
            }
            Component::Prefix(_) | Component::RootDir => {
                return Err(format!("The name is not a relative path: {name}"))
            }
            _ => {}
        }
    }
    if relative.as_os_str().is_empty() {
        return Err("The name is empty".to_owned());
    }
    let mut built = destination.to_path_buf();
    for component in relative.components() {
        built.push(component);
        match fs::symlink_metadata(&built) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(format!(
                        "The destination is reached through a link: {}",
                        built.display()
                    ));
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!("Cannot inspect {}: {error}", built.display()));
            }
        }
    }
    Ok(built)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("iso-archive-out-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        dir
    }

    #[test]
    fn an_existing_output_is_refused() {
        let dir = scratch("refuse");
        let path = dir.join("disc.bin");
        std::fs::write(&path, b"old").expect("the file is written");
        let error = resolve_output_path(&path, OverwritePolicy::Refuse)
            .expect_err("an existing output is refused");
        assert!(error.contains("already exists"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_unique_output_moves_beside_the_old_one() {
        let dir = scratch("unique");
        let path = dir.join("disc.bin");
        std::fs::write(&path, b"old").expect("the file is written");
        let chosen =
            resolve_output_path(&path, OverwritePolicy::Unique).expect("a free name is found");
        assert_eq!(
            chosen.file_name().and_then(|name| name.to_str()),
            Some("disc-1.bin")
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(unix)]
    #[test]
    fn a_link_is_never_written_through() {
        let dir = scratch("link");
        let target = dir.join("target.bin");
        let link = dir.join("link.bin");
        std::fs::write(&target, b"old").expect("the file is written");
        std::os::unix::fs::symlink(&target, &link).expect("the link is created");
        let error =
            resolve_output_path(&link, OverwritePolicy::Replace).expect_err("a link is refused");
        assert!(error.contains("link"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_staging_file_is_moved_into_place() {
        let dir = scratch("atomic");
        let path = dir.join("disc.bin");
        write_bytes(&path, b"payload").expect("the file is written");
        assert_eq!(
            std::fs::read(&path).expect("the file reads back"),
            b"payload"
        );
        assert!(!staging_path(&path).exists(), "the staging file is gone");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_name_that_reaches_out_of_the_destination_is_refused() {
        let dir = scratch("traversal");
        let error = resolve_destination(&dir, "../escape.txt").expect_err("a traversal is refused");
        assert!(error.contains("reaches out"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
