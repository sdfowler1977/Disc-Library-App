// A second player instance is for automatic selection only. Never replay
// a manual choice, a cancelled task, or a title that has already begun.
fn retry_selection(error: &str, prior: bool, manual: bool, selected: bool) -> bool {
    !prior
        && !manual
        && !selected
        && (crate::playback::menu_needs_help(error)
            || crate::playback::menu_needs_help(&format!("{error}."))
            || error == "DVD player could not finish opening the disc"
            || error == "Unable to start menu")
}

fn eject_original(
    original: &Drive,
    mut list: impl FnMut() -> Vec<Drive>,
    mut open: impl FnMut(&Drive) -> R<()>,
    mut wait: impl FnMut(),
) -> &'static str {
    if original.key.is_empty() {
        return "eject_skipped";
    }
    let mut sent = false;
    for attempt in 0..3 {
        if !list().contains(original) {
            return if sent { "ejected" } else { "eject_skipped" };
        }
        if open(original).is_ok() {
            sent = true;
            for _ in 0..16 {
                wait();
                if !list().contains(original) {
                    return "ejected";
                }
            }
        } else if attempt < 2 {
            for _ in 0..4 {
                wait();
            }
        }
    }
    "eject_failed"
}
fn release_disc(d: &Drive) -> &'static str {
    for _ in 0..20 {
        let lock = crate::queue::reader_lock(d);
        if let Ok(_permit) = lock.try_lock() {
            return eject_original(d, drives, eject, || {
                thread::sleep(Duration::from_millis(250))
            });
        }
        thread::sleep(Duration::from_millis(250));
    }
    "eject_busy"
}
fn temporary_destination(error: &str) -> bool {
    error.starts_with("Movie folder unavailable.")
        || error == "Copy verification failed"
        || error == "Size mismatch"
        || if cfg!(windows) {
            [
                32, 33, 53, 54, 55, 58, 59, 64, 67, 121, 1231, 1232, 1236, 1237,
            ]
            .iter()
            .any(|n| error.contains(&format!("(os error {n})")))
        } else {
            [11, 16, 100, 101, 103, 104, 107, 110, 112, 113, 116]
                .iter()
                .any(|n| error.contains(&format!("(os error {n})")))
        }
}
impl Job {
    fn wait_destination(&mut self, tx: &Sender<Job>, attempt: usize, reason: &str) -> R<()> {
        self.check()?;
        crate::reliability::step(self, "destination_retry", reason);
        self.event(
            tx,
            "Waiting",
            0.,
            &format!("Reconnecting to movie folder · Retry {} of 3", attempt + 1),
        );
        for _ in 0..[8, 32, 80][attempt] {
            self.check()?;
            thread::sleep(Duration::from_millis(250));
        }
        self.check()
    }
    fn check_destination(&mut self, tx: &Sender<Job>, cfg: &Config) -> R<PathBuf> {
        let root = Path::new(&cfg.dest);
        // If no explicit per-job resolution was chosen yet, honor the user's
        // configured `disc.duplicate_policy` when a matching copy exists.
        if self.duplicate_resolution == DuplicateResolution::Prompt && root.is_dir() {
            if let Ok(Some(existing)) = find_existing_copy(root, &self.name) {
                let policy = configured_duplicate_policy();
                match policy.as_str() {
                    "always_side_by_side" => {
                        self.duplicate_resolution = DuplicateResolution::SaveSideBySide;
                    }
                    "auto_side_by_side" => {
                        let audit = audit_existing_copy(&existing, cfg);
                        if audit.upgrade_or_defect_reason.is_some() {
                            self.duplicate_resolution = DuplicateResolution::SaveSideBySide;
                        }
                    }
                    "auto_replace" => {
                        let audit = audit_existing_copy(&existing, cfg);
                        if !existing.is_dir() && audit.upgrade_or_defect_reason.is_some() {
                            self.duplicate_resolution = DuplicateResolution::ReplaceExisting;
                        }
                    }
                    _ => {}
                }
            }
        }
        // When saving side-by-side, lock in the non-colliding sibling title up
        // front so both the final filename and MP4/verified.json metadata match.
        if self.duplicate_resolution == DuplicateResolution::SaveSideBySide && root.is_dir() {
            if find_existing_copy(root, &self.name)?.is_some() {
                self.name = unique_side_by_side_title(root, &self.name, cfg)?;
                let _ = self.persist();
            }
        }
        for n in 0..3 {
            match preflight_for_job(cfg, &self.name, "mp4", self.duplicate_resolution) {
                Err(e) if self.drive.is_some() && temporary_destination(&e) => {
                    self.wait_destination(tx, n, &e)?
                }
                result => return result.map(|(p, _)| p),
            }
        }
        preflight_for_job(cfg, &self.name, "mp4", self.duplicate_resolution).map(|(p, _)| p)
    }
}
#[test]
fn retries_never_override_manual_or_cancelled_selection() {
    for e in [
        "Menu action did not open a feature",
        "Play did not select a feature. No output published.",
        "Play boundary mismatch 0",
        "Unable to start menu",
    ] {
        assert!(retry_selection(e, false, false, false));
        assert!(!retry_selection(e, true, false, false));
        assert!(!retry_selection(e, false, true, false));
        assert!(!retry_selection(e, false, false, true));
    }
    for e in [
        "DVD menu cancelled",
        "Stopped by user",
        "Disc changed",
        "DVD read failed",
    ] {
        assert!(!retry_selection(e, false, false, false));
    }
}
#[test]
fn eject_retries_busy_drive_but_never_a_replacement() {
    let d = Drive {
        root: "D:/".into(),
        key: "old".into(),
        label: "Movie".into(),
        kind: "DVD".into(),
    };
    let mut scans = 0;
    let mut calls = 0;
    let result = eject_original(
        &d,
        || {
            scans += 1;
            if scans <= 3 {
                vec![d.clone()]
            } else {
                vec![]
            }
        },
        |_| {
            calls += 1;
            if calls == 1 {
                Err("busy".into())
            } else {
                Ok(())
            }
        },
        || {},
    );
    assert_eq!((result, calls), ("ejected", 2));
    let mut scans = 0;
    let mut calls = 0;
    let result = eject_original(
        &d,
        || {
            scans += 1;
            if scans == 1 {
                vec![d.clone()]
            } else {
                vec![Drive {
                    key: "other".into(),
                    ..d.clone()
                }]
            }
        },
        |_| {
            calls += 1;
            Err("busy".into())
        },
        || {},
    );
    assert_eq!((result, calls), ("eject_skipped", 1));
    let mut calls = 0;
    let result = eject_original(
        &d,
        || vec![d.clone()],
        |_| {
            calls += 1;
            Ok(())
        },
        || {},
    );
    assert_eq!((result, calls), ("eject_failed", 3));
}
#[test]
fn only_retry_temporary_transfer_errors() {
    for e in [
        "Movie folder unavailable. Reconnect",
        "Size mismatch",
        "Copy verification failed",
    ] {
        assert!(temporary_destination(e))
    }
    for e in [
        "Stopped by user",
        "Low space.",
        "Existing title preserved.",
        "Access denied.",
        "Damaged DVD picture or sound",
    ] {
        assert!(!temporary_destination(e))
    }
}
