//! One live, cancellable request per data directory. Only the owning thread
//! can submit it. A notice left after a crash can never restart a countdown.
use crate::disc::{Io, R};
use crate::queue::{home, id, save};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Power {
    #[default]
    None,
    Sleep,
    Shutdown,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub(crate) struct Notice {
    pub id: String,
    pub power: String,
    pub remaining_seconds: u64,
    deadline_ms: u64,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn directory() -> PathBuf {
    home().join("completion")
}

fn lock_file(dir: &Path, name: &str) -> R<File> {
    File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(name))
        .msg()
}

fn transaction(dir: &Path) -> R<File> {
    let lock = lock_file(dir, "state.lock")?;
    lock.lock().msg()?;
    Ok(lock)
}

fn read(dir: &Path) -> R<Option<Notice>> {
    match fs::read(dir.join("pending.json")) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|e| e.to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

fn live(dir: &Path) -> R<Option<Notice>> {
    match lock_file(dir, "owner.lock")?.try_lock() {
        Ok(()) => Ok(None),
        Err(std::fs::TryLockError::WouldBlock) => read(dir),
        Err(e) => Err(e.to_string()),
    }
}

fn pending_in(dir: &Path) -> R<Option<Notice>> {
    if !dir.join("pending.json").try_exists().msg()? {
        return Ok(None);
    }
    let _state = transaction(dir)?;
    let mut active = live(dir)?;
    if let Some(n) = &mut active {
        n.remaining_seconds = n.deadline_ms.saturating_sub(now_ms()).div_ceil(1000);
    }
    Ok(active)
}

pub(crate) fn pending() -> R<Option<Notice>> {
    pending_in(&directory())
}

fn cancel_in(dir: &Path, expected: &str) -> R<Notice> {
    if !dir.exists() {
        return Err("No pending power request".into());
    }
    let _state = transaction(dir)?;
    let notice = live(dir)?.ok_or("No pending power request")?;
    if notice.id != expected {
        return Err("Power request changed. Check status before cancelling".into());
    }
    fs::remove_file(dir.join("pending.json")).msg()?;
    Ok(notice)
}

pub(crate) fn cancel(expected: &str) -> R<Notice> {
    cancel_in(&directory(), expected)
}

pub(super) fn validate_delay(seconds: u64) -> R<u64> {
    if seconds == 0 {
        return Err("Power confirmation requires a positive number of seconds".into());
    }
    seconds
        .checked_mul(1000)
        .and_then(|ms| now_ms().checked_add(ms))
        .ok_or_else(|| "Power confirmation deadline overflows".to_string())
}

fn countdown(
    dir: &Path,
    action: Power,
    seconds: u64,
    stopped: impl Fn() -> bool,
    submit: impl FnOnce(bool) -> R<()>,
) -> R<bool> {
    let label = match action {
        Power::None => return Err("Select a power action".into()),
        Power::Shutdown => "shutdown",
        Power::Sleep => "sleep",
    };
    fs::create_dir_all(dir).msg()?;
    let path = dir.join("pending.json");
    let _owner;
    let notice;
    {
        let _state = transaction(dir)?;
        _owner = lock_file(dir, "owner.lock")?;
        _owner.try_lock().map_err(|e| match e {
            std::fs::TryLockError::WouldBlock => "Another power request is pending".into(),
            _ => e.to_string(),
        })?;
        notice = Notice {
            id: id(),
            power: label.into(),
            remaining_seconds: seconds,
            deadline_ms: validate_delay(seconds)?,
        };
        save(
            &path,
            &serde_json::to_string(&notice).map_err(|e| e.to_string())?,
        )?;
    }
    // Wall time is only for displaying the deadline. Clock changes cannot
    // shorten the actual confirmation period.
    let started = Instant::now();
    let wait = Duration::from_secs(seconds);
    eprintln!("Pending {label} in {seconds} s. Cancel with --scheduled-completion-actions cancel_power '{{\"request_id\":\"{}\"}}'", notice.id);
    loop {
        let left = wait.saturating_sub(started.elapsed());
        if stopped() || left.is_zero() {
            break;
        }
        if !path.try_exists().msg()? {
            return Ok(false);
        }
        std::thread::sleep(left.min(Duration::from_millis(100)));
    }
    {
        // Cancellation and final claim are mutually exclusive. A removed
        // or replaced notice always disarms the original request.
        let _state = transaction(dir)?;
        if read(dir)?.as_ref() != Some(&notice) {
            return Ok(false);
        }
        fs::remove_file(&path).msg()?;
    }
    if stopped() || started.elapsed() < wait {
        return Ok(false);
    }
    submit(action == Power::Sleep)?;
    Ok(true)
}

pub(super) fn request(action: Power, seconds: u64, stopped: impl Fn() -> bool) -> R<bool> {
    #[cfg(windows)]
    use disc_os_ffi::platform_win::request_power;
    #[cfg(target_os = "linux")]
    use disc_os_ffi::wayland_pipewire::request_power;
    countdown(&directory(), action, seconds, stopped, request_power)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            let dir = std::env::temp_dir().join(format!("power-{}", id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn power_countdown_cancel_is_scoped_and_exclusive() {
        let dir = Scratch::new();
        std::thread::scope(|scope| {
            let task = scope.spawn(|| {
                countdown(
                    &dir.0,
                    Power::Shutdown,
                    10,
                    || false,
                    |_| panic!("cancelled"),
                )
            });
            let start = Instant::now();
            let active = loop {
                if let Some(n) = pending_in(&dir.0).unwrap() {
                    break n;
                }
                assert!(start.elapsed() < Duration::from_secs(5));
                std::thread::sleep(Duration::from_millis(10));
            };
            assert_eq!(active.power, "shutdown");
            assert!(active.remaining_seconds > 0);
            assert!(countdown(
                &dir.0,
                Power::Sleep,
                1,
                || false,
                |_| panic!("second owner")
            )
            .is_err());
            assert!(cancel_in(&dir.0, "other").is_err());
            assert_eq!(cancel_in(&dir.0, &active.id).unwrap().id, active.id);
            assert!(!task.join().unwrap().unwrap());
            assert!(cancel_in(&dir.0, &active.id).is_err());
        });
        assert!(pending_in(&dir.0).unwrap().is_none());
    }

    #[test]
    fn power_submission_waits_and_propagates_os_refusal() {
        let dir = Scratch::new();
        let called = AtomicBool::new(false);
        let start = Instant::now();
        assert!(countdown(
            &dir.0,
            Power::Sleep,
            1,
            || false,
            |sleep| {
                assert!(sleep);
                assert!(start.elapsed() >= Duration::from_secs(1));
                assert!(pending_in(&dir.0)?.is_none());
                assert!(!called.swap(true, Ordering::AcqRel));
                Ok(())
            }
        )
        .unwrap());
        assert!(called.load(Ordering::Acquire));
        assert_eq!(
            countdown(
                &dir.0,
                Power::Shutdown,
                1,
                || false,
                |sleep| {
                    assert!(!sleep);
                    Err("inhibited".into())
                }
            )
            .unwrap_err(),
            "inhibited"
        );
        assert!(pending_in(&dir.0).unwrap().is_none());
    }

    #[test]
    fn a_stale_notice_or_stopped_owner_never_requests_power() {
        let dir = Scratch::new();
        fs::write(dir.0.join("pending.json"), b"interrupted").unwrap();
        assert!(pending_in(&dir.0).unwrap().is_none());
        assert!(!countdown(&dir.0, Power::Shutdown, 60, || true, |_| panic!("stopped")).unwrap());
        assert!(!dir.0.join("pending.json").exists());
    }
}
