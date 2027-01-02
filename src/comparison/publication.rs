#[cfg(test)]
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Removes a staged sibling temporary file automatically unless committed.
struct StagingDir(PathBuf);
impl Drop for StagingDir {
    fn drop(&mut self) {
        // This runs after the held file closes, even on systems with
        // delete-pending handles. Never remove unexpected contents.
        let _ = std::fs::remove_dir(&self.0);
    }
}

struct TempFileGuard {
    path: PathBuf,
    file: std::fs::File,
    _dir: StagingDir,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf, file: std::fs::File) -> Self {
        Self {
            _dir: StagingDir(parent_dir(&path).to_path_buf()),
            path,
            file,
            active: true,
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn disarm(&mut self) {
        self.active = false;
    }

    fn owns(&self, path: &Path) -> bool {
        same_open_file(&self.file, path)
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            remove_if_same(&self.path, &self.file);
        }
    }
}

fn same_identity(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        return a.dev() == b.dev() && a.ino() == b.ino();
    }
    #[cfg(not(unix))]
    {
        let _ = (a, b);
        false
    }
}

fn same_open_file(file: &std::fs::File, path: &Path) -> bool {
    #[cfg(unix)]
    {
        return matches!((file.metadata(), std::fs::symlink_metadata(path)),
            (Ok(held), Ok(named)) if same_identity(&held, &named));
    }
    #[cfg(windows)]
    {
        if !std::fs::symlink_metadata(path)
            .is_ok_and(|m| m.is_file() && !m.file_type().is_symlink())
        {
            return false;
        }
        let Ok(named) = std::fs::File::open(path) else {
            return false;
        };
        return matches!((disc_os_ffi::fs::file_identity(file), disc_os_ffi::fs::file_identity(&named)),
            (Some(a), Some(b)) if a == b);
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, path);
        false
    }
}

fn remove_if_same(path: &Path, file: &std::fs::File) {
    if same_open_file(file, path) {
        let _ = std::fs::remove_file(path);
    }
}

fn parent_dir(path: &Path) -> &Path {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    }
}

fn reject_parent_dir(path: &Path, key: &str) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "The ab_compare {key} path must not contain parent directory traversal ('..')"
        ));
    }
    Ok(())
}

fn ensure_output_absent(path: &Path, label: &str) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                Err(format!(
                    "Refusing to write {label} through symlink {}",
                    path.display()
                ))
            } else {
                Err(format!(
                    "Refusing to overwrite existing {label} {}",
                    path.display()
                ))
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("{}: {err}", path.display())),
    }
}

fn resolve_target_path(path: &Path) -> Option<PathBuf> {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return Some(canonical);
    }
    let parent = parent_dir(path);
    let canonical_parent = std::fs::canonicalize(parent).ok()?;
    let name = path.file_name()?;
    Some(canonical_parent.join(name))
}

pub(crate) fn same_file_target(candidate: &Path, input: &Path) -> bool {
    if candidate == input {
        return true;
    }
    if let (Ok(a), Ok(b)) = (std::path::absolute(candidate), std::path::absolute(input)) {
        if a == b {
            return true;
        }
    }
    if let (Some(a), Some(b)) = (resolve_target_path(candidate), resolve_target_path(input)) {
        if a == b {
            return true;
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(ma), Ok(mb)) = (std::fs::metadata(candidate), std::fs::metadata(input)) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
        if let (Ok(ma), Ok(mb)) = (
            std::fs::symlink_metadata(candidate),
            std::fs::symlink_metadata(input),
        ) {
            if ma.dev() == mb.dev() && ma.ino() == mb.ino() {
                return true;
            }
        }
    }
    false
}

fn reserve_temp_sibling(target: &Path) -> R<(TempFileGuard, std::fs::File)> {
    let parent = parent_dir(target);
    let file_name = target
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("Invalid output file name {}", target.display()))?;
    for _ in 0..64 {
        // A private, unpredictable sibling directory also contains scratch
        // paths opened internally by container writers.
        let mut entropy = [0; 16];
        getrandom::fill(&mut entropy).map_err(|e| e.to_string())?;
        let dir = parent.join(format!(".comparison-{:032x}", u128::from_le_bytes(entropy)));
        #[cfg(unix)]
        let mut builder = std::fs::DirBuilder::new();
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        match builder.create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("{}: {e}", target.display())),
        }
        let candidate = dir.join(file_name);
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => {
                let guard = TempFileGuard::new(candidate, file);
                let writer = guard
                    .file
                    .try_clone()
                    .map_err(|e| format!("{}: {e}", guard.path.display()))?;
                return Ok((guard, writer));
            }
            Err(err) => {
                let _ = std::fs::remove_dir(&dir);
                return Err(format!("{}: {err}", target.display()));
            }
        }
    }
    Err(format!(
        "Unable to allocate temporary staging file beside {}",
        target.display()
    ))
}

fn write_bytes_staged(target: &Path, bytes: &[u8]) -> R<TempFileGuard> {
    let (guard, mut file) = reserve_temp_sibling(target)?;
    file.write_all(bytes)
        .and_then(|_| file.sync_data())
        .map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(guard)
}

fn commit_no_clobber(guard: TempFileGuard, target: &Path, label: &str) -> R<()> {
    commit_no_clobber_with_link(guard, target, label, publish_exclusive)
}

fn publish_exclusive(from: &Path, to: &Path) -> std::io::Result<()> {
    // Prefer a single no-replace move where the filesystem supports it.
    // These are sibling paths, so there is no cross-volume copy.
    #[cfg(windows)]
    {
        disc_os_ffi::fs::publish_no_replace(from, to).map_err(std::io::Error::other)
    }
    #[cfg(not(windows))]
    {
        #[cfg(target_os = "linux")]
        if disc_os_ffi::fs::rename_noreplace(from, to).map_err(std::io::Error::other)? {
            return Ok(());
        }
        std::fs::hard_link(from, to)
    }
}

fn commit_no_clobber_with_link(
    mut guard: TempFileGuard,
    target: &Path,
    label: &str,
    link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> R<()> {
    ensure_output_absent(target, label)?;
    if !guard.owns(guard.path()) {
        return Err(format!("Staged {label} was replaced before publication"));
    }
    match link(guard.path(), target) {
        Ok(()) => {
            if !guard.owns(target) {
                return Err(format!("Published {label} does not match the staged file"));
            }
            remove_if_same(guard.path(), &guard.file);
            guard.disarm();
            Ok(())
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Err(format!(
            "Refusing to overwrite existing {label} {}",
            target.display()
        )),
        // Hard-link creation is atomic no-replace. Other filesystems need an
        // equally strong primitive; a check followed by rename is not one.
        Err(err)
            if matches!(
                err.kind(),
                std::io::ErrorKind::Unsupported | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            Err(format!(
                "Cannot publish {label} without atomic no-replace support: {err}"
            ))
        }
        Err(err) => Err(format!("{}: {err}", target.display())),
    }
}

fn commit_pair(
    staged_output: TempFileGuard,
    output: &Path,
    staged_sidecar: Option<(PathBuf, TempFileGuard)>,
) -> R<Option<String>> {
    commit_pair_between(staged_output, output, staged_sidecar, || {})
}

fn commit_pair_between(
    staged_output: TempFileGuard,
    output: &Path,
    staged_sidecar: Option<(PathBuf, TempFileGuard)>,
    between_links: impl FnOnce(),
) -> R<Option<String>> {
    // Resolve collisions before either link becomes public. POSIX has no
    // compare-and-unlink primitive for public names. If a non-cooperating
    // writer wins the second link *after* this preflight, retain the complete
    // first file and report the partial publication instead of risking removal
    // of a replacement during an identity-check/unlink race.
    if let Some((path, guard)) = &staged_sidecar {
        ensure_output_absent(path, "metrics sidecar")?;
        if !guard.owns(guard.path()) {
            return Err("Staged metrics file changed".into());
        }
    }
    let output_file = staged_output.file.try_clone().map_err(|e| e.to_string())?;
    commit_no_clobber(staged_output, output, "comparison output")?;
    if let Some((sidecar, guard)) = staged_sidecar {
        between_links();
        if !same_open_file(&output_file, output) {
            return Err("Comparison output changed externally before sidecar publication".into());
        }
        if let Err(err) = commit_no_clobber(guard, &sidecar, "metrics sidecar") {
            let status = if same_open_file(&output_file, output) {
                "comparison output retained"
            } else {
                "comparison output changed externally"
            };
            return Err(format!("{err}; {status}"));
        }
        if !same_open_file(&output_file, output) {
            return Err("Comparison output changed externally during sidecar publication".into());
        }
        let abs_sidecar = std::path::absolute(&sidecar).unwrap_or(sidecar);
        Ok(Some(abs_sidecar.display().to_string()))
    } else {
        Ok(None)
    }
}

fn stage_still(
    path: &Path,
    format: &OutputFormat,
    frame: &Frame,
    budget: &BudgetGuard,
) -> R<TempFileGuard> {
    let high_depth_png =
        matches!(format, OutputFormat::Png) && frame.bit_depth > 8 && frame.precise.is_some();
    let resident_bytes = if high_depth_png {
        frame.resident()
    } else {
        frame.rgb.len() as u64
    };
    let stage_budget = budget.with_reserved(resident_bytes, "still output frame")?;
    let bytes = match format {
        OutputFormat::Png => {
            if high_depth_png {
                let exact = frame.precise.as_deref().unwrap();
                let include_alpha = exact.iter().any(|px| px[3] != u16::MAX);
                encode_png16_with_budget(
                    frame.width,
                    frame.height,
                    exact,
                    include_alpha,
                    &stage_budget,
                )?
            } else {
                encode_png_with_budget(frame.width, frame.height, &frame.rgb, &stage_budget)?
            }
        }
        OutputFormat::Bmp => {
            encode_bmp_with_budget(frame.width, frame.height, &frame.rgb, &stage_budget)?
        }
        OutputFormat::Video(_) => unreachable!("the still path never carries a video"),
    };
    stage_budget.check_disk(bytes.len() as u64, "staged still output")?;
    write_bytes_staged(path, &bytes)
}

#[cfg(test)]
mod publication_tests {
    use super::*;

    fn test_target(label: &str) -> PathBuf {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "comparison-publication-{}-{seq}-{label}",
            std::process::id()
        ))
    }

    #[test]
    fn occupied_target_is_preserved() {
        let target = test_target("occupied");
        let (guard, mut file) = reserve_temp_sibling(&target).unwrap();
        file.write_all(b"ours").unwrap();
        std::fs::write(&target, b"theirs").unwrap();
        assert!(commit_no_clobber(guard, &target, "output").is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"theirs");
        std::fs::remove_file(target).unwrap();
    }

    #[test]
    fn replaced_stage_is_not_removed_by_guard() {
        let target = test_target("stage");
        let (guard, file) = reserve_temp_sibling(&target).unwrap();
        drop(file);
        let stage = guard.path().to_path_buf();
        std::fs::remove_file(&stage).unwrap();
        std::fs::write(&stage, b"theirs").unwrap();
        drop(guard);
        assert_eq!(std::fs::read(&stage).unwrap(), b"theirs");
        std::fs::remove_file(&stage).unwrap();
        std::fs::remove_dir(parent_dir(&stage)).unwrap();
    }

    #[test]
    fn sidecar_conflict_rolls_back_only_our_output() {
        let output = test_target("output");
        let sidecar = test_target("sidecar");
        let (guard, mut file) = reserve_temp_sibling(&output).unwrap();
        file.write_all(b"ours").unwrap();
        drop(file);
        let (side_guard, side_file) = reserve_temp_sibling(&sidecar).unwrap();
        drop(side_file);
        std::fs::write(&sidecar, b"theirs").unwrap();
        assert!(commit_pair(guard, &output, Some((sidecar.clone(), side_guard))).is_err());
        assert!(!output.exists());
        assert_eq!(std::fs::read(&sidecar).unwrap(), b"theirs");
        std::fs::remove_file(sidecar).unwrap();
    }

    #[test]
    fn atomic_move_does_not_replace_an_intervening_writer() {
        let output = test_target("interleaved");
        let staged = write_bytes_staged(&output, b"ours").unwrap();
        let result = commit_no_clobber_with_link(staged, &output, "comparison", |from, to| {
            std::fs::write(to, b"competing writer")?;
            publish_exclusive(from, to)
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&output).unwrap(), b"competing writer");
        std::fs::remove_file(output).unwrap();
    }

    #[test]
    fn late_sidecar_collision_cannot_remove_a_new_owners_output() {
        let output = test_target("handoff");
        let sidecar = test_target("late-sidecar");
        let video = write_bytes_staged(&output, b"ours").unwrap();
        let metrics = write_bytes_staged(&sidecar, b"our measurements").unwrap();
        let result = commit_pair_between(video, &output, Some((sidecar.clone(), metrics)), || {
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    assert_eq!(std::fs::read(&output).unwrap(), b"ours");
                    std::fs::remove_file(&output).unwrap();
                    std::fs::write(&output, b"replacement").unwrap();
                    std::fs::write(&sidecar, b"other measurements").unwrap();
                });
            });
        });
        assert!(result.unwrap_err().contains("changed externally"));
        assert_eq!(std::fs::read(&output).unwrap(), b"replacement");
        assert_eq!(std::fs::read(&sidecar).unwrap(), b"other measurements");
        std::fs::remove_file(output).unwrap();
        std::fs::remove_file(sidecar).unwrap();
    }

    #[test]
    fn unsupported_link_never_renames_over_a_destination() {
        let target = test_target("unsupported");
        let (guard, file) = reserve_temp_sibling(&target).unwrap();
        drop(file);
        let result = commit_no_clobber_with_link(guard, &target, "output", |_, to| {
            std::fs::write(to, b"other writer").unwrap();
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "no links",
            ))
        });
        assert!(result.unwrap_err().contains("atomic no-replace"));
        assert_eq!(std::fs::read(&target).unwrap(), b"other writer");
        std::fs::remove_file(target).unwrap();
    }

    #[test]
    fn published_name_replaced_during_link_is_never_removed_by_guard() {
        let target = test_target("replaced-output");
        let (guard, file) = reserve_temp_sibling(&target).unwrap();
        drop(file);
        let result = commit_no_clobber_with_link(guard, &target, "output", |from, to| {
            std::fs::hard_link(from, to)?;
            std::fs::remove_file(to)?;
            std::fs::write(to, b"other writer")
        });
        assert!(result.is_err());
        assert_eq!(std::fs::read(&target).unwrap(), b"other writer");
        std::fs::remove_file(target).unwrap();
    }
}
