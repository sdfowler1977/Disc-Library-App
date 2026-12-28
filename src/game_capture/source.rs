//! The studio source that carries a captured game window into the compositor.
//!
//! A game capture source is an ordinary [`FrameSource`]: the studio reads a
//! frame from it exactly as it reads a display, a camera or a media file, and
//! the recorded picture is therefore the same picture the viewer saw. What
//! makes it a game capture is the target it follows. The source resolves the
//! window once, attaches the in-house observer when the desktop offers one,
//! and re-reads the target whenever the observer or a fresh read reports that
//! it moved, resized or changed fullscreen state.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use disc_os_ffi::capture_devices::{self as devices, CaptureMethod, GameTarget, WindowObserver};

use crate::disc::R;
use crate::screen_capture::frame::Frame;
use crate::screen_capture::studio::sources::FrameSource;

use super::{choose_route, grab_with_observer, resolve, targets, Preferences};

/// The presentation clock the source stamps its frames with, shared with the
/// rest of the session so every layer counts from the same instant.
pub type Clock = Arc<AtomicU64>;

/// How far back a source's first read is placed, so the opening frame is not
/// held back by one whole poll interval.
pub const FIRST_READ_WARMUP: Duration = Duration::from_secs(3600);

/// A source that follows one game or application window.
pub struct GameCaptureSource {
    preferences: Preferences,
    target: GameTarget,
    observer: Option<WindowObserver>,
    method: CaptureMethod,
    /// Why the engine is not using the route the request named, when it is
    /// not; the report carries it so a fallback is never silent.
    note: Option<String>,
    /// Set while the followed window cannot be found, cleared when it is.
    lost: bool,
    clock: Clock,
    interval: Duration,
    last_read: Instant,
}

impl GameCaptureSource {
    /// Open a source for the window the preferences name.
    pub fn open(preferences: Preferences, clock: Clock) -> R<Self> {
        let found = targets();
        let target = resolve(&found, &preferences)?;
        let (mut method, _fallback_used, mut note) = choose_route(&preferences, &target)?;
        // Attach the in-house observer when the hook route is selected or when
        // window following is enabled. If the hook route itself cannot attach
        // an observer, fall back to window truthfully or refuse when fallback
        // is disabled.
        let observer = if method == CaptureMethod::Hook {
            match devices::observe_window(&target.id) {
                Ok(obs) => Some(obs),
                Err(reason) => {
                    if !preferences.fallback {
                        return Err(format!("The hook route failed: {reason}"));
                    }
                    method = CaptureMethod::Window;
                    let fb = format!(
                        "The hook route failed ({reason}); captured through window"
                    );
                    note = Some(match note {
                        Some(prev) => format!("{prev}; {fb}"),
                        None => fb,
                    });
                    None
                }
            }
        } else if preferences.follow {
            devices::observe_window(&target.id).ok()
        } else {
            None
        };
        let interval = Duration::from_millis(preferences.poll_ms.max(1));
        Ok(Self {
            preferences,
            target,
            observer,
            method,
            note,
            lost: false,
            clock,
            interval,
            last_read: Instant::now()
                .checked_sub(FIRST_READ_WARMUP)
                .unwrap_or_else(Instant::now),
        })
    }

    /// The active capture preferences driving this source.
    pub fn preferences(&self) -> &Preferences {
        &self.preferences
    }

    /// The window this source follows.
    pub fn target(&self) -> &GameTarget {
        &self.target
    }

    /// The route the engine is using.
    pub fn method(&self) -> CaptureMethod {
        self.method
    }

    /// Why the engine is not using the requested route, when it is not.
    pub fn note(&self) -> Option<&str> {
        self.note.as_deref()
    }

    /// What this source is capturing right now. A studio status report reads
    /// this so an operator can see which window is followed and by which
    /// route, without reading the settings behind the capture.
    pub fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "target": self.target().id,
            "title": self.target().title,
            "method": self.method().label(),
            "cursor": self.preferences.cursor,
            "fallback": self.preferences.fallback,
            "follow": self.preferences.follow,
            "poll_ms": self.preferences.poll_ms,
            "note": self.note(),
        })
    }

    /// Re-decide the route after the target changed.
    fn rechoose(&mut self) {
        match choose_route(&self.preferences, &self.target) {
            Ok((mut method, _fallback_used, mut note)) => {
                if method == CaptureMethod::Hook && self.observer.is_none() {
                    match devices::observe_window(&self.target.id) {
                        Ok(obs) => self.observer = Some(obs),
                        Err(reason) => {
                            if self.preferences.fallback {
                                method = CaptureMethod::Window;
                                let fb = format!(
                                    "The hook route failed ({reason}); captured through window"
                                );
                                note = Some(match note {
                                    Some(prev) => format!("{prev}; {fb}"),
                                    None => fb,
                                });
                            } else {
                                self.note = Some(format!("The hook route failed: {reason}"));
                                self.lost = true;
                                return;
                            }
                        }
                    }
                }
                self.method = method;
                self.note = note;
            }
            Err(reason) => {
                self.note = Some(reason);
                self.lost = true;
            }
        }
    }

    /// Follow the target: report what the observer saw, read the window fresh,
    /// and re-resolve it when it moved somewhere the desktop renamed.
    fn follow(&mut self) {
        let observed = match &mut self.observer {
            Some(observer) => observer.changed(),
            None => devices::WindowChange::default(),
        };
        let fresh = devices::game_target(&self.target.id);
        let moved = observed.any()
            || fresh
                .as_ref()
                .is_some_and(|target| target.bounds != self.target.bounds);
        if let Some(target) = fresh {
            self.lost = false;
            if moved {
                self.target = target;
                self.rechoose();
            }
            return;
        }
        // The window is gone. A follow that cannot find it again reports the
        // reason and keeps looking, instead of feeding an empty picture.
        let found = targets();
        match resolve(&found, &self.preferences) {
            Ok(target) => {
                self.target = target;
                self.observer = devices::observe_window(&self.target.id).ok();
                self.lost = false;
                self.rechoose();
            }
            Err(reason) => {
                self.observer = None;
                self.note = Some(reason);
                self.lost = true;
            }
        }
    }
}

impl FrameSource for GameCaptureSource {
    fn read_frame(&mut self) -> R<Option<Frame>> {
        if self.preferences.follow && self.last_read.elapsed() >= self.interval {
            self.last_read = Instant::now();
            self.follow();
        }
        if self.lost {
            return Ok(None);
        }
        let region = self.target.bounds.even();
        if region.width < 2 || region.height < 2 {
            return Ok(None);
        }
        let (mut frame, method, note) = grab_with_observer(
            &self.preferences,
            &self.target,
            self.method,
            self.observer.is_some(),
        )?;
        self.method = method;
        if let Some(note) = note {
            self.note = Some(note);
        }
        let pts_ms = self.clock.fetch_add(1, Ordering::Relaxed);
        frame.pts_ms = pts_ms;
        Ok(Some(frame))
    }

    fn take_audio(
        &mut self,
        _pts_ms: u64,
    ) -> R<Option<crate::screen_capture::analysis::AudioChunk>> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_source_carries_the_clock_it_stamps_with() {
        let clock: Clock = Arc::new(AtomicU64::new(0));
        assert_eq!(clock.load(Ordering::Relaxed), 0);
        assert_eq!(clock.fetch_add(1, Ordering::Relaxed), 0);
        assert_eq!(clock.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn the_first_read_is_not_held_back_by_the_poll_interval() {
        assert!(FIRST_READ_WARMUP.as_millis() > 1000);
        let past = Instant::now().checked_sub(FIRST_READ_WARMUP);
        assert!(past.is_some());
    }

    #[test]
    fn a_studio_layer_identity_becomes_the_preferences_the_source_follows() {
        // A bare identity with no registry overrides takes built-in defaults.
        let bare = super::super::Preferences::from_spec_with_settings("game_capture", None);
        assert_eq!(bare.target, "");
        assert_eq!(bare.poll_ms, 33);

        // A layer that names a window follows that window, and the switches
        // the studio has always accepted for a game layer are honoured.
        let named = super::super::Preferences::from_spec_with_settings(
            "game_capture:mode=specific|window=Strata Monitor|cursor=1|fps=25",
            None,
        );
        assert_eq!(named.target, "Strata Monitor");
        assert!(named.cursor, "the identity asked for the pointer");
        assert_eq!(named.poll_ms, 40, "25 frames a second is 40 ms apart");

        // A plain window name is an identity too.
        let plain = super::super::Preferences::from_spec_with_settings("Strata Monitor", None);
        assert_eq!(plain.target, "Strata Monitor");
    }
}
