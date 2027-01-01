//! One ordered pass builds the public response. No second library of paths,
//! tag records, staged files or cloned JSON plans is retained.
use super::*;
use std::collections::VecDeque;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};

fn scan(
    root: &Path,
    recursive: bool,
    cancel: Option<&AtomicBool>,
    mut visit: impl FnMut(PathBuf) -> R<()>,
) -> R<()> {
    // Only the remaining siblings of active directories are needed. Expand a
    // directory in component order to match Path::cmp on the full paths.
    let mut pending = vec![(root.to_owned(), true)];
    while let Some((path, dir)) = pending.pop() {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err("Cancelled".into());
        }
        if !dir {
            visit(path)?;
            continue;
        }
        let start = pending.len();
        let io = |e: std::io::Error| format!("Cannot read {}: {e}", path.display());
        for entry in fs::read_dir(&path).map_err(io)? {
            let entry = entry.map_err(io)?;
            let kind = entry.file_type().map_err(io)?;
            if (recursive && kind.is_dir())
                || (kind.is_file() && crate::media_organizer::is_media(&entry.path()))
            {
                pending.push((entry.path(), kind.is_dir()));
            }
        }
        pending[start..].sort_unstable_by(|a, b| b.0.cmp(&a.0));
    }
    Ok(())
}

struct Worker {
    input: SyncSender<PathBuf>,
    output: Receiver<R<Plan>>,
}

fn resolve(mut plan: Plan, claimed: &mut Claims, collision: &str) -> R<Value> {
    if plan.state == "renamed" {
        let (path, choice) = resolve_destination(&plan.destination, collision, claimed)?;
        plan.destination = path;
        match choice {
            "skip" => {
                plan.state = "skipped";
                plan.note = "The name was already taken".into();
            }
            "rename" => plan.note = "The name was taken, so a numbered name was used".into(),
            _ => {}
        }
    }
    // The public contract uses text paths. Refuse lossy conversions before
    // publication so Apply can safely use the very same rows as Preview.
    let mut row = json!({
        "source":plan.source.to_str().ok_or("Cannot represent source path as text")?,
        "destination":plan.destination.to_str().ok_or("Cannot represent destination path as text")?,
        "rule":plan.rule, "kind":plan.kind, "state":plan.state,
    });
    row["tags"] = plan.tags;
    if !plan.note.is_empty() {
        row["note"] = plan.note.into();
    }
    Ok(row)
}

fn preflight(
    root: &Path,
    config: &Config,
    workers: u64,
    cancel: Option<&AtomicBool>,
) -> R<Vec<Value>> {
    let rules = config.chosen();
    let run = |path: PathBuf| {
        let (tags, extra) = inputs::read(root, &path)?;
        plan(root, Item { path, tags, extra }, config, &rules)
    };
    let mut claimed = Claims::new();
    let mut rows = Vec::new();
    let mut accept = |next: R<Plan>| -> R<()> {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err("Cancelled".into());
        }
        rows.push(resolve(next?, &mut claimed, &config.collision)?);
        Ok(())
    };
    // std::sync::mpsc::sync_channel(0) is a rendezvous with zero buffered
    // messages, keeping one file in flight per active worker. Workers
    // start on demand and are reused. Drain in input order, even for ties.
    std::thread::scope(|scope| -> R<()> {
        let mut active: VecDeque<Worker> = VecDeque::new();
        let receive = |worker: &Worker| {
            worker
                .output
                .recv()
                .map_err(|_| "The naming worker failed".to_owned())?
        };
        let mut can_spawn = true;
        scan(root, config.recursive, cancel, |path| {
            if can_spawn && (active.len() as u64) < workers {
                let (input, paths) = sync_channel(0);
                let (results, output) = sync_channel(0);
                let run = &run;
                let started = std::thread::Builder::new().spawn_scoped(scope, move || {
                    for path in paths {
                        if results.send(run(path)).is_err() {
                            break;
                        }
                    }
                });
                if started.is_ok() {
                    input.send(path).map_err(|_| "The naming worker failed")?;
                    active.push_back(Worker { input, output });
                    return Ok(());
                }
                can_spawn = false;
            }
            if let Some(worker) = active.pop_front() {
                accept(receive(&worker))?;
                worker
                    .input
                    .send(path)
                    .map_err(|_| "The naming worker failed")?;
                active.push_back(worker);
                Ok(())
            } else {
                accept(run(path))
            }
        })?;
        for worker in active {
            accept(receive(&worker))?;
        }
        Ok(())
    })?;
    Ok(rows)
}

fn publish(row: &Value) -> R<()> {
    let source = Path::new(row["source"].as_str().ok_or("Missing source")?);
    let target = Path::new(row["destination"].as_str().ok_or("Missing destination")?);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    }
    // Preflight treats even other source files as occupied. A direct
    // no-replace move also protects against a new file arriving afterwards.
    disc_os_ffi::fs::atomic_move_no_replace(source, target)
        .map_err(|e| format!("Cannot move to {}: {e}", target.display()))
}

pub(super) fn operation(
    root: &Path,
    config: &Config,
    action: &str,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let workers = worker_count(config.workers);
    let mut rows = preflight(root, config, workers, cancel)?;
    let (mut renamed, mut skipped, mut failed, mut unchanged) = (0usize, 0usize, 0usize, 0usize);
    for row in &mut rows {
        match row["state"].as_str() {
            Some("renamed") => {
                if action == "apply" {
                    if let Err(reason) = publish(row) {
                        row["state"] = "failed".into();
                        row["note"] = reason.into();
                        failed += 1;
                        continue;
                    }
                }
                renamed += 1;
            }
            Some("skipped" | "unmatched") => skipped += 1,
            Some("unchanged") => unchanged += 1,
            _ => unreachable!("preflight produced an unknown state"),
        }
    }
    let mut response = json!({
        "action":action, "root":root.display().to_string(), "files":rows.len(),
        "renamed":renamed, "skipped":skipped, "failed":failed, "unchanged":unchanged,
        "workers_used":workers, "config":config_value(config),
    });
    response["plans"] = Value::Array(rows);
    Ok(response)
}
