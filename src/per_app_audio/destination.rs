// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Publish a complete recording in the directory checked at start. Never
//! open the destination for writing, even when replacement was requested.
use super::R;
use std::fs::{self, File, Metadata, OpenOptions};
use std::path::{Component, Path, PathBuf};

pub(super) struct Destination {
    pub path: PathBuf,
    final_path: PathBuf,
    temporary: PathBuf,
    replace: bool,
    _parents: Vec<File>,
}

fn link(meta: &Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Includes junctions and other reparse points.
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

fn check_target(path: &Path, replace: bool) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(info) if link(&info) || !info.is_file() => {
            Err("The output must be a regular file, never a symlink or directory.".into())
        }
        Ok(_) if !replace => Err(
            "The output already exists. Choose a new file or explicitly set overwrite to true."
                .into(),
        ),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("Cannot inspect the recording destination: {e}")),
    }
}

fn directory(parent: &Path) -> R<(PathBuf, Vec<File>)> {
    let mut pinned = Vec::new();
    let mut dir = PathBuf::new();
    for component in parent.components() {
        dir.push(component);
        if !matches!(component, Component::Normal(_)) {
            continue;
        }
        let mut options = OpenOptions::new();
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // O_PATH | O_DIRECTORY | O_NOFOLLOW. Resolve every subsequent
            // component relative to this handle, even if the parent moves.
            #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
            const DIRECTORY_NOFOLLOW: i32 = 0o40000 | 0o100000;
            #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
            const DIRECTORY_NOFOLLOW: i32 = 0o200000 | 0o400000;
            options
                .read(true)
                .custom_flags(0o10000000 | DIRECTORY_NOFOLLOW);
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // Open the reparse point itself, and disallow directory renames
            // while any part of the recording path is in use.
            options
                .read(true)
                .access_mode(0x80)
                .custom_flags(0x02200000)
                .share_mode(3);
        }
        let file = options.open(&dir).map_err(|e| {
            format!("Cannot open recording directory (symlinks are not allowed): {e}")
        })?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_dir() || link(&meta) {
            return Err("The output parent must be a directory without symlinks.".into());
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            dir = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
            pinned.clear();
        }
        pinned.push(file);
    }
    Ok((dir, pinned))
}

impl Destination {
    pub fn prepare(path: &Path, replace: bool) -> R<(Self, File)> {
        let raw = path.to_str().ok_or("Invalid output path")?;
        if raw.contains('\0')
            || raw
                .split(['/', '\\'])
                .any(|part| matches!(part, "." | ".."))
        {
            return Err(
                "The output path cannot contain . or .. traversal components or NUL.".into(),
            );
        }
        #[cfg(windows)]
        {
            use std::path::Prefix;
            for component in path.components() {
                match component {
                    Component::Prefix(prefix)
                        if !matches!(prefix.kind(), Prefix::Disk(_) | Prefix::UNC(_, _))
                            || !path.has_root() =>
                    {
                        return Err("Unsupported device or drive-relative output path".into())
                    }
                    Component::Normal(text)
                        if text.to_string_lossy().contains(':')
                            || text.to_string_lossy().ends_with(['.', ' ']) =>
                    {
                        return Err("Invalid output component or alternate data stream".into())
                    }
                    _ => {}
                }
            }
        }
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        let (dir, parents) = directory(path.parent().ok_or("Missing recording directory")?)?;
        let final_path = dir.join(path.file_name().ok_or("Missing output filename")?);
        check_target(&final_path, replace)?;
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|e| e.to_string())?;
        let temporary = dir.join(format!(
            ".recording-{:032x}.part",
            u128::from_ne_bytes(random)
        ));
        let mut options = OpenOptions::new();
        options.create_new(true).write(true).read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options
            .open(&temporary)
            .map_err(|e| format!("Cannot create a recording in the output directory: {e}"))?;
        Ok((
            Self {
                path,
                final_path,
                temporary,
                replace,
                _parents: parents,
            },
            file,
        ))
    }

    pub fn publish(mut self, file: File) -> R<u64> {
        file.sync_all()
            .map_err(|e| format!("Cannot flush recording: {e}"))?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        let stored = fs::symlink_metadata(&self.temporary).map_err(|e| e.to_string())?;
        if !stored.is_file() || link(&stored) {
            return Err("The temporary recording was replaced".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (meta.dev(), meta.ino()) != (stored.dev(), stored.ino()) {
                return Err("The temporary recording was replaced".into());
            }
        }
        drop(file);
        check_target(&self.final_path, self.replace)?;
        if self.replace {
            fs::rename(&self.temporary, &self.final_path).map_err(|e| e.to_string())?;
        } else {
            #[cfg(windows)]
            disc_os_ffi::fs::publish_no_replace(&self.temporary, &self.final_path)?;
            #[cfg(target_os = "linux")]
            if !disc_os_ffi::fs::rename_noreplace(&self.temporary, &self.final_path)? {
                // A hard link is also an atomic, no-replace publication.
                fs::hard_link(&self.temporary, &self.final_path).map_err(|e| e.to_string())?;
                return Ok(meta.len());
            }
        }
        self.temporary.clear();
        Ok(meta.len())
    }
}

impl Drop for Destination {
    fn drop(&mut self) {
        if !self.temporary.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.temporary);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn publication_never_clobbers_a_competing_writer() {
        let dir =
            std::env::temp_dir().join(format!("application-recording-race-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("track.wav");
        let (one, mut a) = Destination::prepare(&path, false).unwrap();
        let (two, mut b) = Destination::prepare(&path, false).unwrap();
        a.write_all(b"first").unwrap();
        b.write_all(b"second").unwrap();
        assert!(!path.exists());
        assert_eq!(one.publish(a).unwrap(), 5);
        assert!(two.publish(b).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"first");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_link_added_after_preflight_cannot_redirect_explicit_replacement() {
        let dir = std::env::temp_dir().join(format!("recording-link-race-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("recording.flac");
        let other = dir.join("other");
        fs::write(&other, b"preserve").unwrap();
        let (destination, mut file) = Destination::prepare(&path, true).unwrap();
        file.write_all(b"recording").unwrap();
        std::os::unix::fs::symlink(&other, &path).unwrap();
        assert!(destination.publish(file).is_err());
        assert!(path.is_symlink());
        assert_eq!(fs::read(&other).unwrap(), b"preserve");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn replacing_a_parent_with_a_link_does_not_redirect_an_open_recording() {
        let root = std::env::temp_dir().join(format!(
            "application-recording-parent-{}",
            std::process::id()
        ));
        let original = root.join("original");
        let moved = root.join("moved");
        fs::create_dir_all(&original).unwrap();
        let (d, mut f) = Destination::prepare(&original.join("record.wav"), true).unwrap();
        f.write_all(b"captured").unwrap();
        fs::rename(&original, &moved).unwrap();
        std::os::unix::fs::symlink(&root, &original).unwrap();
        fs::write(root.join("record.wav"), b"sentinel").unwrap();
        d.publish(f).unwrap();
        assert_eq!(fs::read(root.join("record.wav")).unwrap(), b"sentinel");
        assert_eq!(fs::read(moved.join("record.wav")).unwrap(), b"captured");
        fs::remove_dir_all(root).unwrap();
    }
}
