//! Private ISO staging and owned scratch storage.

use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static NEXT_SCRATCH: AtomicU64 = AtomicU64::new(0);
const SECTOR_BYTES: u64 = 2048;

pub(super) struct Scratch {
    path: PathBuf,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl Scratch {
    pub(super) fn new(parent: &Path) -> Result<Self, String> {
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() {
                continue;
            }
            let meta = fs::symlink_metadata(ancestor)
                .map_err(|e| format!("inspect {}: {e}", ancestor.display()))?;
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "scratch parent traverses symlink: {}",
                    ancestor.display()
                ));
            }
        }
        let parent_meta = fs::symlink_metadata(parent)
            .map_err(|e| format!("inspect {}: {e}", parent.display()))?;
        if !parent_meta.is_dir() || parent_meta.file_type().is_symlink() {
            return Err(format!(
                "scratch parent is not a real directory: {}",
                parent.display()
            ));
        }
        loop {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(|e| format!("clock: {e}"))?
                .as_nanos();
            let n = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(
                ".watch-scratch-{}-{stamp:x}-{n:x}",
                std::process::id()
            ));
            #[cfg(unix)]
            let created = {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = fs::DirBuilder::new();
                builder.mode(0o700);
                builder.create(&path)
            };
            #[cfg(not(unix))]
            let created = fs::create_dir(&path);
            match created {
                Ok(()) => {
                    #[cfg(unix)]
                    let identity = {
                        use std::os::unix::fs::MetadataExt;
                        let meta = fs::symlink_metadata(&path)
                            .map_err(|e| format!("inspect {}: {e}", path.display()))?;
                        (meta.dev(), meta.ino())
                    };
                    return Ok(Self {
                        path,
                        #[cfg(unix)]
                        identity,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("create {}: {e}", path.display())),
            }
        }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let Ok(meta) = fs::symlink_metadata(&self.path) else {
            return;
        };
        if !meta.is_dir() || meta.file_type().is_symlink() {
            return;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (meta.dev(), meta.ino()) != self.identity {
                return;
            }
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub(super) fn stage_iso(iso: &Path, stage: &Path) -> Result<PathBuf, String> {
    use crate::disc_mastering::iso_udf::{safe_image_component, safe_image_path, verify_iso_image};
    let report = verify_iso_image(iso)?;
    let files = if report.joliet_files.is_empty() {
        &report.iso_files
    } else {
        &report.joliet_files
    };
    let mut selected = Vec::new();
    let mut destinations = BTreeSet::new();
    for (name, (lba, len, _)) in files {
        safe_image_path(name)?;
        let mut parts = name.split('/');
        if !parts.next().unwrap_or("").eq_ignore_ascii_case("VIDEO_TS") {
            continue;
        }
        let relative: Vec<String> = parts.map(|part| part.to_ascii_uppercase()).collect();
        if relative.is_empty() {
            continue;
        }
        for part in &relative {
            safe_image_component(part)?;
        }
        let key = relative.join("/");
        if !destinations.insert(key.clone()) {
            return Err(format!("colliding ISO staging path {key:?}"));
        }
        selected.push((name, relative, *lba, *len));
    }
    if selected.is_empty() {
        return Err("ISO contains no VIDEO_TS files".into());
    }
    for path in &destinations {
        let mut prefix = String::new();
        for component in path
            .split('/')
            .take(path.split('/').count().saturating_sub(1))
        {
            if !prefix.is_empty() {
                prefix.push('/');
            }
            prefix.push_str(component);
            if destinations.contains(&prefix) {
                return Err(format!("file/directory ISO staging collision {prefix:?}"));
            }
        }
    }
    fs::create_dir(stage).map_err(|e| format!("reserve {}: {e}", stage.display()))?;
    let root = stage.join("VIDEO_TS");
    fs::create_dir(&root).map_err(|e| format!("create {}: {e}", root.display()))?;
    let mut dirs = BTreeSet::new();
    let mut image = File::open(iso).map_err(|e| format!("open {}: {e}", iso.display()))?;
    let mut buffer = vec![0u8; 1 << 20];
    for (name, parts, lba, len) in selected {
        let mut target = root.clone();
        for dir in &parts[..parts.len() - 1] {
            target.push(dir);
            if dirs.insert(target.clone()) {
                fs::create_dir(&target).map_err(|e| format!("create {}: {e}", target.display()))?;
            }
        }
        target.push(parts.last().unwrap());
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|e| format!("create {}: {e}", target.display()))?;
        image
            .seek(SeekFrom::Start(u64::from(lba) * SECTOR_BYTES))
            .map_err(|e| format!("seek {}: {e}", iso.display()))?;
        let mut remaining = len;
        while remaining > 0 {
            let want = remaining.min(buffer.len() as u64) as usize;
            image
                .read_exact(&mut buffer[..want])
                .map_err(|e| format!("read {name}: {e}"))?;
            out.write_all(&buffer[..want])
                .map_err(|e| format!("write {}: {e}", target.display()))?;
            remaining -= want as u64;
        }
    }
    Ok(stage.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn private_parent() -> PathBuf {
        loop {
            let stamp = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let n = NEXT_SCRATCH.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "scratch-test-{}-{stamp:x}-{n:x}",
                std::process::id()
            ));
            match fs::create_dir(&path) {
                Ok(()) => return path,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create test parent: {e}"),
            }
        }
    }

    #[test]
    fn scratch_owns_only_its_unique_directory() {
        let parent = private_parent();
        let survivor = parent.join("user-data");
        fs::create_dir(&survivor).unwrap();
        fs::write(survivor.join("keep"), b"user").unwrap();
        let first = Scratch::new(&parent).unwrap();
        let second = Scratch::new(&parent).unwrap();
        assert_ne!(first.path(), second.path());
        let first_path = first.path().to_path_buf();
        let second_path = second.path().to_path_buf();
        drop(first);
        assert!(!first_path.exists());
        assert!(second_path.is_dir());
        assert_eq!(fs::read(survivor.join("keep")).unwrap(), b"user");
        drop(second);
        assert!(!second_path.exists());
        fs::remove_dir_all(parent).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn scratch_refuses_symlink_parent_and_replacement() {
        use std::os::unix::fs::symlink;
        let parent = private_parent();
        let link = parent.with_extension("link");
        symlink(&parent, &link).unwrap();
        assert!(Scratch::new(&link).is_err());
        let scratch = Scratch::new(&parent).unwrap();
        let name = scratch.path().to_path_buf();
        let displaced = parent.join("displaced");
        fs::rename(&name, &displaced).unwrap();
        fs::create_dir(&name).unwrap();
        fs::write(name.join("keep"), b"user").unwrap();
        drop(scratch);
        assert_eq!(fs::read(name.join("keep")).unwrap(), b"user");
        fs::remove_dir_all(parent).unwrap();
        fs::remove_file(link).unwrap();
    }
}
