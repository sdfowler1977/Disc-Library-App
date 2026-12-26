// Take a snapshot before opening a source for parsing. Capture change time
// separately on Unix so restoring the old mtime cannot hide an intervening edit.
#[derive(Clone, PartialEq)]
struct FileState {
    size: u64,
    modified: SystemTime,
    created: Option<SystemTime>,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl FileState {
    fn snapshot(path: &Path, follow: bool) -> R<Option<Self>> {
        let result = if follow {
            fs::metadata(path)
        } else {
            fs::symlink_metadata(path)
        };
        let meta = match result {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        if !(meta.is_file() || (!follow && meta.is_symlink())) {
            return Err(format!("{} is not a regular file", path.display()));
        }
        Ok(Some(Self {
            size: meta.len(),
            modified: meta
                .modified()
                .map_err(|e| format!("{}: {e}", path.display()))?,
            created: meta.created().ok(),
            #[cfg(unix)]
            identity: {
                use std::os::unix::fs::MetadataExt;
                (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec())
            },
        }))
    }

    fn source(path: &Path) -> R<Self> {
        Self::snapshot(path, true)?.ok_or_else(|| {
            format!(
                "{}: {}",
                path.display(),
                std::io::Error::from(std::io::ErrorKind::NotFound)
            )
        })
    }
}

// An output only becomes visible after every source and sidecar has been
// successfully staged. Dropping an unfinished plan discards its own temps.
struct StagedFile {
    target: PathBuf,
    temporary: PathBuf,
    previous: Option<FileState>,
    staged: Option<FileState>,
}

impl Drop for StagedFile {
    fn drop(&mut self) {
        if !self.temporary.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.temporary);
        }
    }
}

impl StagedFile {
    fn create(target: &Path, replace: bool) -> R<(Self, File)> {
        let previous = FileState::snapshot(target, false)?;
        if previous.is_some() && !replace {
            return Err(format!(
                "{} already exists; pass overwrite to replace it",
                target.display()
            ));
        }
        let (temporary, file) = create_temp_file(target)?;
        Ok((
            Self {
                target: target.to_owned(),
                temporary,
                previous,
                staged: None,
            },
            file,
        ))
    }

    fn seal(&mut self, file: File) -> R<()> {
        file.sync_all()
            .map_err(|e| format!("{}: {e}", self.temporary.display()))?;
        drop(file);
        self.staged = Some(FileState::source(&self.temporary)?);
        Ok(())
    }

    fn validate(&self) -> R<()> {
        check_cancelled()?;
        if FileState::snapshot(&self.temporary, false)? != self.staged {
            return Err(format!("Staged data for {} changed", self.target.display()));
        }
        if FileState::snapshot(&self.target, false)? != self.previous {
            return Err(format!(
                "{} changed or already exists since staging began",
                self.target.display()
            ));
        }
        Ok(())
    }

    fn publish(&mut self) -> R<()> {
        self.validate()?;
        if self.previous.is_none() {
            // Atomic create-if-absent. Never fall back to a replacing rename,
            // even on a volume which does not support hard links.
            fs::hard_link(&self.temporary, &self.target).map_err(|e| {
                format!(
                    "Cannot publish {} without replacing it: {e}",
                    self.target.display()
                )
            })?;
        } else {
            fs::rename(&self.temporary, &self.target)
                .map_err(|e| format!("Cannot replace {}: {e}", self.target.display()))?;
            self.temporary.clear();
        }
        Ok(())
    }
}

struct Edit {
    source: PathBuf,
    original: FileState,
    imported: Option<(PathBuf, FileState)>,
    outputs: Vec<StagedFile>,
    result: Value,
}

impl Edit {
    fn validate(&self) -> R<()> {
        if FileState::source(&self.source)? != self.original {
            return Err(format!("{} changed while editing", self.source.display()));
        }
        if let Some((sidecar, original)) = &self.imported {
            if FileState::source(sidecar)? != *original {
                return Err(format!("{} changed during import", sidecar.display()));
            }
        }
        for output in &self.outputs {
            output.validate()?;
        }
        Ok(())
    }
}

fn publish_edits(mut edits: Vec<Edit>) -> R<Vec<Value>> {
    // Serialize only the short check/commit phase across local callers.
    static PUBLICATION: Mutex<()> = Mutex::new(());
    let _lock = PUBLICATION.lock().unwrap_or_else(|e| e.into_inner());
    for edit in &edits {
        edit.validate()
            .map_err(|e| format!("{e}. No outputs committed."))?;
    }
    let mut results = Vec::new();
    results
        .try_reserve_exact(edits.len())
        .map_err(|_| "Cannot allocate edit results")?;
    let mut count = 0;
    let mut failure = None;
    'batch: for edit in &mut edits {
        if let Err(e) = edit.validate() {
            failure = Some(e);
            break;
        }
        for output in &mut edit.outputs {
            if let Err(e) = output.publish() {
                failure = Some(e);
                break 'batch;
            }
            count += 1;
        }
        results.push(std::mem::take(&mut edit.result));
    }
    if let Some(error) = failure {
        let paths: Vec<_> = edits
            .iter()
            .flat_map(|edit| &edit.outputs)
            .map(|item| item.target.display().to_string())
            .collect();
        // Many filesystems cannot commit multiple names atomically. Report
        // exactly where publication stopped so retries can target only the rest.
        let report = json!({
            "committed": &paths[..count],
            "failed": &paths[count],
            "unstarted": &paths[count + 1..],
        });
        return Err(format!("{error}. Publication: {report}"));
    }
    Ok(results)
}

fn stage_sidecar(
    path: &Path,
    format: &str,
    tags: &TagMap,
    container: Container,
    overwrite: bool,
    fields: Option<&Value>,
) -> R<StagedFile> {
    check_sidecar_target(path, overwrite)?;
    let (mut staged, mut file) = StagedFile::create(path, overwrite)?;
    match format {
        "json" => {
            // Serialize borrowed inventories directly. In particular an artwork
            // payload does not require a second tree and a third text buffer.
            let _window = Reservation::new(4096, "sidecar encoding")?;
            let mut sink = std::io::BufWriter::with_capacity(4096, &mut file);
            let document = JsonSidecar {
                format: SIDECAR_MARKER,
                tags,
                fields,
            };
            serde_json::to_writer_pretty(&mut sink, &document)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            sink.write_all(b"\n")
                .and_then(|_| sink.flush())
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        "nfo" => {
            let size = tags.iter().fold(0u64, |n, (k, v)| {
                n.saturating_add((k.len() + v.len()) as u64)
            });
            let _text = Reservation::new(
                size.saturating_mul(14).saturating_add(512),
                "sidecar encoding",
            )?;
            let text = export_nfo(tags, container)?;
            for chunk in text.as_bytes().chunks(65536) {
                check_cancelled()?;
                file.write_all(chunk)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
            }
        }
        _ => return Err(format!("Unknown sidecar format {format:?}")),
    }
    check_cancelled()?;
    staged.seal(file)?;
    Ok(staged)
}
