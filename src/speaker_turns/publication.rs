//! Stage every file beside its destination. Keep originals until the entire
//! set is published and the final cancellation check has passed.
use super::{check, Stop};
use disc_os_ffi::fs::{atomic_move_no_replace, same_file_identity};
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

struct Pending {
    target: PathBuf,
    dir: PathBuf,
    saved: bool,
    published: bool,
}

#[derive(Default)]
pub(super) struct Outputs {
    files: Vec<Pending>,
    created: Vec<PathBuf>,
}

impl Outputs {
    pub fn add(&mut self, path: &Path, inputs: &[&Path], overwrite: bool) -> Result<File, String> {
        crate::audio_io::refuse_parent_dir_segments(path, "speaker output")?;
        let leaf = path.file_name().ok_or("Missing output file name")?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut missing = Vec::new();
        for ancestor in parent.ancestors() {
            if ancestor.as_os_str().is_empty() || ancestor.exists() {
                break;
            }
            missing.push(ancestor);
        }
        for dir in missing.into_iter().rev() {
            match fs::create_dir(dir) {
                Ok(()) => self.created.push(dir.to_owned()),
                Err(e) if e.kind() == ErrorKind::AlreadyExists && dir.is_dir() => (),
                Err(e) => return Err(format!("Cannot create {}: {e}", dir.display())),
            }
        }
        let parent = parent
            .canonicalize()
            .map_err(|e| format!("{}: {e}", parent.display()))?;
        let target = parent.join(leaf);
        if inputs
            .iter()
            .any(|input| same_file_identity(&target, input))
            || self
                .files
                .iter()
                .any(|p| target == p.target || same_file_identity(&target, &p.target))
        {
            return Err(format!(
                "Speaker output aliases an input or another output: {}",
                path.display()
            ));
        }
        let exists = match target.symlink_metadata() {
            Ok(m) if !m.is_file() || !overwrite => {
                return Err(format!(
                    "Output already exists or is not a regular file: {}",
                    path.display()
                ))
            }
            Ok(_) => true,
            Err(e) if e.kind() == ErrorKind::NotFound => false,
            Err(e) => return Err(format!("Cannot inspect {}: {e}", path.display())),
        };
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = parent.join(format!(".speaker-{}-{id}", std::process::id()));
            match fs::create_dir(&dir) {
                Ok(()) => break dir,
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot stage {}: {e}", path.display())),
            }
        };
        let part = dir.join("pending");
        self.files.push(Pending {
            target,
            dir,
            saved: false,
            published: false,
        });
        let file =
            File::create_new(&part).map_err(|e| format!("Cannot stage {}: {e}", path.display()))?;
        if exists {
            // A hard link keeps the original visible during replacement.
            let original = self.files.last_mut().unwrap();
            fs::hard_link(&original.target, original.dir.join("original"))
                .map_err(|e| format!("Cannot protect existing {}: {e}", path.display()))?;
            original.saved = true;
        }
        Ok(file)
    }

    pub fn text(
        &mut self,
        path: &Path,
        inputs: &[&Path],
        overwrite: bool,
        bytes: &[u8],
    ) -> Result<(), String> {
        let mut file = self.add(path, inputs, overwrite)?;
        file.write_all(bytes)
            .and_then(|_| file.sync_all())
            .map_err(|e| format!("Cannot write {}: {e}", path.display()))
    }

    pub fn publish(mut self, stop: Stop<'_>) -> Result<(), String> {
        for file in &mut self.files {
            check(stop)?;
            let part = file.dir.join("pending");
            if file.saved {
                if !same_file_identity(&file.target, &file.dir.join("original")) {
                    return Err(format!(
                        "Output changed during speaker analysis: {}",
                        file.target.display()
                    ));
                }
                fs::rename(part, &file.target)
            } else {
                atomic_move_no_replace(&part, &file.target)
            }
            .map_err(|e| format!("Cannot publish {}: {e}", file.target.display()))?;
            file.published = true;
        }
        check(stop)?;
        for file in &mut self.files {
            file.published = false;
        }
        self.created.clear();
        Ok(())
    }
}

impl Drop for Outputs {
    fn drop(&mut self) {
        for item in self.files.iter().rev() {
            let original = item.dir.join("original");
            if item.published {
                if item.saved {
                    // Leave the recovery copy intact if the OS refuses restoration.
                    if fs::rename(&original, &item.target).is_err() {
                        continue;
                    }
                } else {
                    let _ = fs::remove_file(&item.target);
                }
            } else if item.saved {
                let _ = fs::remove_file(&original);
            }
            let _ = fs::remove_file(item.dir.join("pending"));
            let _ = fs::remove_dir(&item.dir);
        }
        for dir in self.created.iter().rev() {
            let _ = fs::remove_dir(dir);
        }
    }
}
