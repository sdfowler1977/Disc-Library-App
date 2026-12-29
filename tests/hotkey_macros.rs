//! Checks for the hotkey, macro and automated scene-switching engine: chord
//! matching, macro step ordering, rule priority and debounce hysteresis, and
//! the identity-free JSON profile round trip.
//!
//! The module under test is included directly from the product source, the
//! same way the product wires it.

#[path = "../src/hotkey_macros.rs"]
mod hotkey_macros;

use hotkey_macros::{
    Binding, Engine, FORMAT_MARKER, KeyEvent, KeyStroke, Macro, MacroStep, Modifier, Operation,
    Profile, RuleTrigger, SceneObservation, SceneRule,
};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

fn stroke(text: &str) -> KeyStroke {
    KeyStroke::parse(text).expect("a well-formed key stroke")
}

fn observation(now_ms: u64) -> SceneObservation {
    SceneObservation {
        now_ms,
        window_title: String::new(),
        window_process: String::new(),
        audio_level: 0.0,
        idle_ms: 0,
        time_of_day_ms: 0,
    }
}

fn rule(
    id: &str,
    priority: i64,
    scene: &str,
    trigger: RuleTrigger,
    hold_ms: u64,
    release_ms: u64,
) -> SceneRule {
    SceneRule {
        id: id.to_owned(),
        priority,
        scene: scene.to_owned(),
        trigger,
        hold_ms,
        release_ms,
    }
}

fn engine(profile: Profile) -> Engine {
    Engine::new(profile).expect("a consistent profile")
}

struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("hotkey-macro-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        TempDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Key strokes
// ---------------------------------------------------------------------------

#[test]
fn key_strokes_normalize_modifiers_and_case_fold_keys() {
    // Modifier order and the ctrl/control and meta/super aliases normalize to
    // one canonical form.
    let a = KeyStroke::parse("super+control+shift+f5").unwrap();
    let b = KeyStroke::parse("control+shift+super+f5").unwrap();
    assert_eq!(a, b);
    assert_eq!(a.to_string(), "control+shift+super+f5");
    assert_eq!(
        KeyStroke::parse("ctrl+f5").unwrap(),
        KeyStroke::parse("control+f5").unwrap()
    );
    assert_eq!(
        KeyStroke::parse("meta+f1").unwrap(),
        KeyStroke::parse("super+f1").unwrap()
    );

    // The constructor sorts and deduplicates the modifier set.
    let built = KeyStroke::new(&[Modifier::Super, Modifier::Control, Modifier::Control], "F9");
    assert_eq!(built.to_string(), "control+super+f9");
    assert_eq!(built.modifiers(), &[Modifier::Control, Modifier::Super]);
    assert_eq!(built.key(), "f9");

    // A key is case-folded and trimmed.
    assert_eq!(KeyStroke::parse("  F5  ").unwrap().key(), "f5");
    assert_eq!(KeyStroke::parse("F5").unwrap(), stroke("f5"));
}

#[test]
fn key_strokes_refuse_malformed_text() {
    assert!(KeyStroke::parse("").is_err());
    assert!(KeyStroke::parse("ctrl+").is_err());
    assert!(KeyStroke::parse("bogus+f5").is_err());
    assert!(KeyStroke::parse("ctrl+ctrl+f5").is_err());
}

// ---------------------------------------------------------------------------
// Hotkey dispatch
// ---------------------------------------------------------------------------

#[test]
fn hotkeys_match_the_exact_chord_and_only_on_a_press() {
    let profile = Profile {
        bindings: vec![Binding {
            stroke: stroke("control+shift+f5"),
            operation: Operation::ToggleRecording,
        }],
        ..Default::default()
    };
    let eng = engine(profile);

    let run = |pressed: bool, text: &str| {
        let mut ops = Vec::new();
        let hit = eng
            .dispatch(
                &KeyEvent {
                    pressed,
                    stroke: stroke(text),
                },
                &mut |operation| ops.push(operation),
                &mut |_| {},
            )
            .unwrap();
        (hit.is_some(), ops)
    };

    // The exact chord, pressed, fires the bound operation.
    let (fired, ops) = run(true, "control+shift+f5");
    assert!(fired);
    assert_eq!(ops, vec![Operation::ToggleRecording]);

    // A different modifier set, the bare key, and an extra modifier do not.
    assert!(!run(true, "control+f5").0);
    assert!(!run(true, "f5").0);
    assert!(!run(true, "control+shift+alt+f5").0);

    // A release of the matching chord does not fire.
    assert!(!run(false, "control+shift+f5").0);
}

#[test]
fn a_hotkey_can_be_rebound_and_removed() {
    let mut profile = Profile {
        bindings: vec![Binding {
            stroke: stroke("f5"),
            operation: Operation::ToggleRecording,
        }],
        ..Default::default()
    };
    let eng = engine(profile.clone());

    let fires = |eng: &Engine, text: &str| {
        let mut ops = Vec::new();
        let hit = eng
            .dispatch(
                &KeyEvent {
                    pressed: true,
                    stroke: stroke(text),
                },
                &mut |operation| ops.push(operation),
                &mut |_| {},
            )
            .unwrap();
        (hit.is_some(), ops)
    };

    assert_eq!(
        fires(&eng, "f5"),
        (true, vec![Operation::ToggleRecording])
    );

    // Rebinding the same stroke replaces the operation.
    profile.bindings[0].operation = Operation::ToggleStreaming;
    let rebound = engine(profile);
    assert_eq!(
        fires(&rebound, "f5"),
        (true, vec![Operation::ToggleStreaming])
    );

    // Removing the binding leaves the stroke unclaimed.
    let mut removed = rebound.profile().clone();
    removed.bindings.clear();
    let bare = engine(removed);
    assert!(!fires(&bare, "f5").0);
}

// ---------------------------------------------------------------------------
// Macro step ordering
// ---------------------------------------------------------------------------

#[test]
fn macros_run_their_steps_in_order_with_the_configured_delays() {
    let profile = Profile {
        bindings: vec![Binding {
            stroke: stroke("control+f5"),
            operation: Operation::RunMacro {
                name: "opening".to_owned(),
            },
        }],
        macros: vec![Macro {
            name: "opening".to_owned(),
            steps: vec![
                MacroStep {
                    delay_ms: 0,
                    operation: Operation::SwitchScene {
                        scene: "Main".to_owned(),
                    },
                },
                MacroStep {
                    delay_ms: 250,
                    operation: Operation::ToggleSourceMute,
                },
                MacroStep {
                    delay_ms: 1000,
                    operation: Operation::FlushReplayBuffer,
                },
                MacroStep {
                    delay_ms: 0,
                    operation: Operation::ToggleStreaming,
                },
            ],
        }],
        ..Default::default()
    };
    let eng = engine(profile);

    let mut ops = Vec::new();
    let mut waits = Vec::new();
    eng.dispatch(
        &KeyEvent {
            pressed: true,
            stroke: stroke("control+f5"),
        },
        &mut |operation| ops.push(operation),
        &mut |millis| waits.push(millis),
    )
    .unwrap();

    assert_eq!(
        ops,
        vec![
            Operation::SwitchScene {
                scene: "Main".to_owned()
            },
            Operation::ToggleSourceMute,
            Operation::FlushReplayBuffer,
            Operation::ToggleStreaming,
        ]
    );
    // Each non-zero delay is waited once, immediately before its step.
    assert_eq!(waits, vec![250, 1000]);
}

#[test]
fn nested_macros_run_inline_in_order() {
    let inner = Macro {
        name: "inner".to_owned(),
        steps: vec![MacroStep {
            delay_ms: 0,
            operation: Operation::ToggleSourceMute,
        }],
    };
    let outer = Macro {
        name: "outer".to_owned(),
        steps: vec![
            MacroStep {
                delay_ms: 0,
                operation: Operation::SwitchScene {
                    scene: "A".to_owned(),
                },
            },
            MacroStep {
                delay_ms: 0,
                operation: Operation::RunMacro {
                    name: "inner".to_owned(),
                },
            },
            MacroStep {
                delay_ms: 0,
                operation: Operation::ToggleRecording,
            },
        ],
    };
    let profile = Profile {
        bindings: vec![Binding {
            stroke: stroke("f5"),
            operation: Operation::RunMacro {
                name: "outer".to_owned(),
            },
        }],
        macros: vec![outer, inner],
        ..Default::default()
    };
    let eng = engine(profile);

    let mut ops = Vec::new();
    eng.dispatch(
        &KeyEvent {
            pressed: true,
            stroke: stroke("f5"),
        },
        &mut |operation| ops.push(operation),
        &mut |_| {},
    )
    .unwrap();

    assert_eq!(
        ops,
        vec![
            Operation::SwitchScene {
                scene: "A".to_owned()
            },
            Operation::ToggleSourceMute,
            Operation::ToggleRecording,
        ]
    );
}

// ---------------------------------------------------------------------------
// Profile validation
// ---------------------------------------------------------------------------

#[test]
fn profiles_refuse_inconsistent_configurations() {
    // Two bindings on the same stroke, reached through different aliases.
    let duplicate_stroke = Profile {
        bindings: vec![
            Binding {
                stroke: stroke("ctrl+f5"),
                operation: Operation::ToggleRecording,
            },
            Binding {
                stroke: stroke("control+f5"),
                operation: Operation::ToggleStreaming,
            },
        ],
        ..Default::default()
    };
    assert!(Engine::new(duplicate_stroke).is_err());

    // A binding runs a macro that is never defined.
    let undefined = Profile {
        bindings: vec![Binding {
            stroke: stroke("f5"),
            operation: Operation::RunMacro {
                name: "ghost".to_owned(),
            },
        }],
        ..Default::default()
    };
    assert!(Engine::new(undefined).is_err());

    // Two macros that run each other form a cycle.
    let cycle = Profile {
        macros: vec![
            Macro {
                name: "a".to_owned(),
                steps: vec![MacroStep {
                    delay_ms: 0,
                    operation: Operation::RunMacro {
                        name: "b".to_owned(),
                    },
                }],
            },
            Macro {
                name: "b".to_owned(),
                steps: vec![MacroStep {
                    delay_ms: 0,
                    operation: Operation::RunMacro {
                        name: "a".to_owned(),
                    },
                }],
            },
        ],
        ..Default::default()
    };
    assert!(Engine::new(cycle).is_err());

    // Audio thresholds out of order.
    let bad_audio = Profile {
        rules: vec![rule(
            "r",
            1,
            "S",
            RuleTrigger::AudioLevel {
                enter_at: 0.2,
                exit_at: 0.6,
            },
            0,
            0,
        )],
        ..Default::default()
    };
    assert!(Engine::new(bad_audio).is_err());

    // A scheduled minute outside the day.
    let bad_minute = Profile {
        rules: vec![rule(
            "r",
            1,
            "S",
            RuleTrigger::ScheduledWindow { start: 0, end: 1440 },
            0,
            0,
        )],
        ..Default::default()
    };
    assert!(Engine::new(bad_minute).is_err());

    // A rule with no scene.
    let sceneless = Profile {
        rules: vec![rule(
            "r",
            1,
            "",
            RuleTrigger::IdleAtLeast { millis: 1000 },
            0,
            0,
        )],
        ..Default::default()
    };
    assert!(Engine::new(sceneless).is_err());
}

// ---------------------------------------------------------------------------
// Scene switcher: priority, debounce, hysteresis
// ---------------------------------------------------------------------------

#[test]
fn scene_rules_fire_by_priority_and_mask_lower_rules() {
    let high = rule(
        "high",
        10,
        "HighScene",
        RuleTrigger::WindowTitle {
            contains: "chat".to_owned(),
        },
        0,
        0,
    );
    let low = rule(
        "low",
        5,
        "LowScene",
        RuleTrigger::WindowProcess {
            process: "game".to_owned(),
        },
        0,
        0,
    );
    // The lower-priority rule is listed first; the switcher must re-sort.
    let mut eng = engine(Profile {
        rules: vec![low, high],
        ..Default::default()
    });

    // Both conditions hold. The higher-priority rule claims and fires.
    let mut obs = observation(0);
    obs.window_title = "my chat window".to_owned();
    obs.window_process = "game".to_owned();
    let first = eng.evaluate(&obs).unwrap();
    assert_eq!(first.rule_id, "high");
    assert_eq!(first.scene, "HighScene");

    // The same observation again: the claimant still holds (its condition is
    // true) but is disarmed, and the lower rule stays masked.
    assert!(eng.evaluate(&obs).is_none());

    // Once the claimant's condition leaves, the masked rule takes over.
    obs.window_title = "something else".to_owned();
    let second = eng.evaluate(&obs).unwrap();
    assert_eq!(second.rule_id, "low");
    assert_eq!(second.scene, "LowScene");
}

#[test]
fn equal_priority_rules_break_ties_by_id() {
    let zulu = rule(
        "zulu",
        7,
        "Z",
        RuleTrigger::WindowTitle {
            contains: "x".to_owned(),
        },
        0,
        0,
    );
    let alpha = rule(
        "alpha",
        7,
        "A",
        RuleTrigger::WindowTitle {
            contains: "x".to_owned(),
        },
        0,
        0,
    );
    let mut eng = engine(Profile {
        rules: vec![zulu, alpha],
        ..Default::default()
    });
    let mut obs = observation(0);
    obs.window_title = "x".to_owned();
    let fired = eng.evaluate(&obs).unwrap();
    assert_eq!(fired.rule_id, "alpha");
}

#[test]
fn a_rule_needs_a_sustained_condition_before_it_fires() {
    let sustained = rule(
        "r",
        1,
        "S",
        RuleTrigger::WindowTitle {
            contains: "x".to_owned(),
        },
        1000,
        0,
    );
    let mut eng = engine(Profile {
        rules: vec![sustained],
        ..Default::default()
    });

    // The condition turns true at t=0 but does not fire before the hold.
    let mut obs = observation(0);
    obs.window_title = "x".to_owned();
    assert!(eng.evaluate(&obs).is_none());
    obs.now_ms = 999;
    assert!(eng.evaluate(&obs).is_none());
    obs.now_ms = 1000;
    assert!(eng.evaluate(&obs).is_some());

    // An interruption before the hold completes restarts the count.
    let interrupted = rule(
        "r2",
        1,
        "S2",
        RuleTrigger::WindowTitle {
            contains: "y".to_owned(),
        },
        1000,
        0,
    );
    let mut eng = engine(Profile {
        rules: vec![interrupted],
        ..Default::default()
    });
    let mut obs = observation(0);
    obs.window_title = "y".to_owned();
    assert!(eng.evaluate(&obs).is_none());
    obs.now_ms = 900;
    assert!(eng.evaluate(&obs).is_none());
    obs.window_title = "other".to_owned();
    obs.now_ms = 950;
    assert!(eng.evaluate(&obs).is_none());
    obs.window_title = "y".to_owned();
    obs.now_ms = 1000;
    assert!(eng.evaluate(&obs).is_none());
    obs.now_ms = 1999;
    assert!(eng.evaluate(&obs).is_none());
    obs.now_ms = 2000;
    assert!(eng.evaluate(&obs).is_some());
}

#[test]
fn a_fired_rule_rearms_only_after_a_full_release_period() {
    let r = rule(
        "r",
        1,
        "S",
        RuleTrigger::WindowTitle {
            contains: "x".to_owned(),
        },
        0,
        1000,
    );
    let mut eng = engine(Profile {
        rules: vec![r],
        ..Default::default()
    });

    // Fires immediately at t=0 because the hold is zero.
    let mut obs = observation(0);
    obs.window_title = "x".to_owned();
    assert!(eng.evaluate(&obs).is_some());

    // The condition goes false at t=100; the release timer starts.
    obs.window_title = "other".to_owned();
    obs.now_ms = 100;
    assert!(eng.evaluate(&obs).is_none());

    // A flicker true at t=500 before the release elapses resets the release
    // timer and leaves the rule disarmed.
    obs.window_title = "x".to_owned();
    obs.now_ms = 500;
    assert!(eng.evaluate(&obs).is_none());

    // False again at t=600; the release timer restarts from 600.
    obs.window_title = "other".to_owned();
    obs.now_ms = 600;
    assert!(eng.evaluate(&obs).is_none());

    // The release elapses at t=1600; the rule re-arms but does not fire.
    obs.now_ms = 1600;
    assert!(eng.evaluate(&obs).is_none());

    // True again at t=1700; the rule is armed and the hold is zero, so it fires.
    obs.window_title = "x".to_owned();
    obs.now_ms = 1700;
    assert!(eng.evaluate(&obs).is_some());
}

#[test]
fn audio_thresholds_latch_between_their_two_levels() {
    let r = rule(
        "r",
        1,
        "S",
        RuleTrigger::AudioLevel {
            enter_at: 0.6,
            exit_at: 0.2,
        },
        0,
        0,
    );
    let mut eng = engine(Profile {
        rules: vec![r],
        ..Default::default()
    });

    // A level between the thresholds at the start latches quiet.
    let mut obs = observation(0);
    obs.audio_level = 0.3;
    assert!(eng.evaluate(&obs).is_none());

    // Rising above the entry threshold fires.
    obs.audio_level = 0.7;
    obs.now_ms = 100;
    assert!(eng.evaluate(&obs).is_some());

    // Falling between the thresholds holds the latched true, but the rule is
    // disarmed, so it does not re-fire.
    obs.audio_level = 0.4;
    obs.now_ms = 200;
    assert!(eng.evaluate(&obs).is_none());

    // Falling below the exit threshold clears the latch and, with a zero
    // release, re-arms. The condition is false, so nothing fires.
    obs.audio_level = 0.1;
    obs.now_ms = 300;
    assert!(eng.evaluate(&obs).is_none());

    // Rising above the entry threshold again fires.
    obs.audio_level = 0.65;
    obs.now_ms = 400;
    assert!(eng.evaluate(&obs).is_some());
}

#[test]
fn idle_rules_fire_once_the_idle_timer_passes() {
    let r = rule("r", 1, "Away", RuleTrigger::IdleAtLeast { millis: 5000 }, 0, 0);
    let mut eng = engine(Profile {
        rules: vec![r],
        ..Default::default()
    });
    let mut obs = observation(0);
    obs.idle_ms = 4999;
    assert!(eng.evaluate(&obs).is_none());
    obs.idle_ms = 5000;
    let fired = eng.evaluate(&obs).unwrap();
    assert_eq!(fired.scene, "Away");
}

#[test]
fn scheduled_windows_cover_the_day_and_wrap_past_midnight() {
    // A wrapping window 22:00 -> 06:00 covers late evening and early morning.
    for (hour, inside) in [(23u32, true), (5, true), (12, false)] {
        let wrap = rule(
            "wrap",
            1,
            "Night",
            RuleTrigger::ScheduledWindow {
                start: 1320,
                end: 360,
            },
            0,
            0,
        );
        let mut eng = engine(Profile {
            rules: vec![wrap],
            ..Default::default()
        });
        let mut obs = observation(0);
        obs.time_of_day_ms = u64::from(hour) * 3600 * 1000;
        assert_eq!(
            eng.evaluate(&obs).is_some(),
            inside,
            "hour {hour} should be {inside}"
        );
    }

    // A same-day window 06:00 -> 12:00 covers only the morning.
    for (hour, inside) in [(9u32, true), (3, false), (13, false)] {
        let day = rule(
            "day",
            1,
            "Day",
            RuleTrigger::ScheduledWindow {
                start: 360,
                end: 720,
            },
            0,
            0,
        );
        let mut eng = engine(Profile {
            rules: vec![day],
            ..Default::default()
        });
        let mut obs = observation(0);
        obs.time_of_day_ms = u64::from(hour) * 3600 * 1000;
        assert_eq!(
            eng.evaluate(&obs).is_some(),
            inside,
            "hour {hour} should be {inside}"
        );
    }

    // A window whose start equals its end covers the whole day.
    let all = rule(
        "all",
        1,
        "Always",
        RuleTrigger::ScheduledWindow {
            start: 720,
            end: 720,
        },
        0,
        0,
    );
    let mut eng = engine(Profile {
        rules: vec![all],
        ..Default::default()
    });
    let mut obs = observation(0);
    obs.time_of_day_ms = 3 * 3600 * 1000;
    assert!(eng.evaluate(&obs).is_some());
}

// ---------------------------------------------------------------------------
// Profile persistence
// ---------------------------------------------------------------------------

fn rich_profile() -> Profile {
    Profile {
        bindings: vec![Binding {
            stroke: stroke("control+shift+f5"),
            operation: Operation::RunMacro {
                name: "opening".to_owned(),
            },
        }],
        macros: vec![Macro {
            name: "opening".to_owned(),
            steps: vec![
                MacroStep {
                    delay_ms: 250,
                    operation: Operation::SwitchScene {
                        scene: "Main".to_owned(),
                    },
                },
                MacroStep {
                    delay_ms: 0,
                    operation: Operation::ToggleSourceMute,
                },
            ],
        }],
        rules: vec![
            rule(
                "chat",
                10,
                "Chat",
                RuleTrigger::AudioLevel {
                    enter_at: 0.6,
                    exit_at: 0.2,
                },
                1500,
                5000,
            ),
            rule(
                "night",
                5,
                "Night",
                RuleTrigger::ScheduledWindow {
                    start: 1320,
                    end: 360,
                },
                0,
                0,
            ),
        ],
    }
}

#[test]
fn profiles_round_trip_through_the_persisted_file() {
    let profile = rich_profile();
    let temp = TempDir::new("roundtrip");
    let path = temp.file("profile.json");

    profile.save(&path).unwrap();

    // The file carries the readable format marker and a trailing newline.
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.ends_with('\n'));
    let document: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(document["format"].as_str(), Some(FORMAT_MARKER));

    // The round trip is lossless.
    let loaded = Profile::load(&path).unwrap();
    assert_eq!(loaded, profile);

    // An engine loads from the file and runs the same profile.
    let eng = Engine::load(&path).unwrap();
    assert_eq!(eng.profile(), &profile);

    // An engine saves its own profile back through the same atomic write,
    // and the saved form loads losslessly.
    let engine_path = temp.file("engine.json");
    eng.save(&engine_path).unwrap();
    assert_eq!(Profile::load(&engine_path).unwrap(), profile);

    // The atomic part file is consumed by the rename; none is left behind.
    let mut leftovers = 0;
    for entry in fs::read_dir(temp.path()).unwrap() {
        if entry.unwrap().file_name().to_string_lossy().contains(".part") {
            leftovers += 1;
        }
    }
    assert_eq!(leftovers, 0);
}

#[test]
fn the_persisted_profile_carries_no_identity() {
    let profile = rich_profile();
    let temp = TempDir::new("identity");
    let path = temp.file("profile.json");
    profile.save(&path).unwrap();

    let text = fs::read_to_string(&path).unwrap();
    let document: Value = serde_json::from_str(&text).unwrap();
    assert_no_identity_keys(&document);

    // The save directory never leaks into the file.
    assert!(!text.contains(temp.path().to_str().unwrap()));
}

fn assert_no_identity_keys(value: &Value) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                let lower = key.to_lowercase();
                for token in [
                    "user",
                    "host",
                    "machine",
                    "author",
                    "creator",
                    "owner",
                    "path",
                    "home",
                    "date",
                    "stamp",
                    "serial",
                    "uuid",
                    "time",
                ] {
                    assert!(
                        !lower.contains(token),
                        "the key {key:?} carries the identity token {token:?}"
                    );
                }
                assert_no_identity_keys(item);
            }
        }
        Value::Array(items) => {
            for item in items {
                assert_no_identity_keys(item);
            }
        }
        _ => {}
    }
}

#[test]
fn a_newer_file_with_unknown_fields_still_loads() {
    let profile = Profile {
        rules: vec![rule("r", 1, "S", RuleTrigger::IdleAtLeast { millis: 1000 }, 0, 0)],
        ..Default::default()
    };
    let temp = TempDir::new("forward");
    let path = temp.file("profile.json");
    profile.save(&path).unwrap();

    let text = fs::read_to_string(&path).unwrap();
    let mut document: Value = serde_json::from_str(&text).unwrap();
    // A newer writer adds fields this build does not know.
    document["future_field"] = json!("something");
    document["rules"][0]["unknown_rule_field"] = json!(42);
    fs::write(&path, serde_json::to_string_pretty(&document).unwrap()).unwrap();

    let loaded = Profile::load(&path).unwrap();
    assert_eq!(loaded.rules.len(), 1);
    assert_eq!(loaded.rules[0].id, "r");
}

#[test]
fn a_foreign_format_marker_is_refused() {
    let temp = TempDir::new("marker");
    let path = temp.file("profile.json");
    let document = json!({
        "format": "some-other-marker",
        "bindings": [],
        "macros": [],
        "rules": [],
    });
    fs::write(&path, serde_json::to_string_pretty(&document).unwrap()).unwrap();
    let error = Profile::load(&path).unwrap_err();
    assert!(error.contains("unrecognized format marker"), "{error}");
}

#[test]
fn saving_a_different_profile_replaces_the_stored_one_wholesale() {
    let temp = TempDir::new("atomic");
    let path = temp.file("profile.json");
    rich_profile().save(&path).unwrap();
    let before = fs::read_to_string(&path).unwrap();

    let other = Profile {
        rules: vec![rule(
            "only",
            1,
            "Only",
            RuleTrigger::IdleAtLeast { millis: 1 },
            0,
            0,
        )],
        ..Default::default()
    };
    other.save(&path).unwrap();

    // The second save replaces the whole document; the first is gone and no
    // part file survives the rename.
    let after = fs::read_to_string(&path).unwrap();
    assert_ne!(before, after);
    assert!(!after.contains("opening"));
    assert_eq!(Profile::load(&path).unwrap(), other);
    for entry in fs::read_dir(temp.path()).unwrap() {
        assert!(
            !entry.unwrap().file_name().to_string_lossy().contains(".part"),
            "a part file survived the rename"
        );
    }
}

#[test]
fn a_save_that_cannot_write_reports_an_error() {
    let temp = TempDir::new("atomic-fail");
    // The parent directory does not exist, so the part file write fails and
    // the save reports the error instead of pretending to succeed.
    let path = temp.path().join("missing").join("profile.json");
    let error = rich_profile().save(&path).unwrap_err();
    assert!(error.contains("write"), "{error}");
    assert!(!path.exists());
}

#[test]
fn the_catalog_names_every_action_the_vocabulary_offers() {
    // The catalog is the shared list of actions a control surface and a
    // keystroke both bind, so it names every one of them and each name is
    // the one the persisted form carries.
    let catalog = Operation::catalog();
    let names: Vec<&str> = catalog.iter().map(|operation| operation.name()).collect();
    assert_eq!(
        names,
        vec![
            "switch_scene",
            "toggle_source_mute",
            "flush_replay_buffer",
            "toggle_recording",
            "toggle_streaming",
            "add_chapter_marker",
            "split_recording",
            "toggle_recording_pause",
            "mute_source",
            "unmute_source",
            "push_to_talk",
            "push_to_talk_end",
            "run_macro",
        ]
    );
    for operation in &catalog {
        let document = operation.to_json();
        assert_eq!(
            document.get("kind").and_then(|kind| kind.as_str()),
            Some(operation.name()),
            "{document}"
        );
    }
}

#[test]
fn push_to_talk_modifier_first_release_ends_active_talk() {
    let profile = Profile {
        bindings: vec![
            Binding {
                stroke: stroke("control+f13"),
                operation: Operation::PushToTalk {
                    source: Some("1".to_owned()),
                },
            },
            Binding {
                stroke: stroke("alt+f13"),
                operation: Operation::PushToTalk {
                    source: Some("2".to_owned()),
                },
            },
            Binding {
                stroke: stroke("control+shift+f14"),
                operation: Operation::PushToTalk {
                    source: Some("3".to_owned()),
                },
            },
        ],
        ..Default::default()
    };
    let eng = engine(profile);

    let run = |pressed: bool, text: &str| {
        let mut ops = Vec::new();
        let hit = eng
            .dispatch(
                &KeyEvent {
                    pressed,
                    stroke: stroke(text),
                },
                &mut |operation| ops.push(operation),
                &mut |_| {},
            )
            .unwrap();
        (hit, ops)
    };

    // A bare key release when no push-to-talk is active must not fire.
    let (hit, ops) = run(false, "f13");
    assert!(hit.is_none());
    assert!(ops.is_empty());

    // Press control+f13, release Control first, then release f13.
    let (hit, ops) = run(true, "control+f13");
    assert_eq!(hit.unwrap().stroke, stroke("control+f13"));
    assert_eq!(
        ops,
        vec![Operation::PushToTalk {
            source: Some("1".to_owned()),
        }]
    );
    // Repeated press (key auto-repeat) does not break modifier-first release.
    let (_, _) = run(true, "control+f13");

    let (hit, ops) = run(false, "f13");
    let hit = hit.expect("modifier-first release must end active control+f13 PTT");
    assert_eq!(hit.stroke, stroke("control+f13"));
    assert_eq!(
        ops,
        vec![Operation::PushToTalkEnd {
            source: Some("1".to_owned()),
        }]
    );

    // A subsequent bare release after PTT has already ended is a no-op.
    let (hit, ops) = run(false, "f13");
    assert!(hit.is_none());
    assert!(ops.is_empty());

    // Multi-modifier chord: releasing one modifier first (shift+f14) ends PTT.
    let (_, ops) = run(true, "control+shift+f14");
    assert_eq!(
        ops,
        vec![Operation::PushToTalk {
            source: Some("3".to_owned()),
        }]
    );
    let (hit, ops) = run(false, "shift+f14");
    assert_eq!(hit.unwrap().stroke, stroke("control+shift+f14"));
    assert_eq!(
        ops,
        vec![Operation::PushToTalkEnd {
            source: Some("3".to_owned()),
        }]
    );

    // Multi-modifier chord: releasing all modifiers first (bare f14) ends PTT.
    let (_, _) = run(true, "control+shift+f14");
    let (hit, ops) = run(false, "f14");
    assert_eq!(hit.unwrap().stroke, stroke("control+shift+f14"));
    assert_eq!(
        ops,
        vec![Operation::PushToTalkEnd {
            source: Some("3".to_owned()),
        }]
    );
}

#[test]
fn matches_active_push_to_talk_release_tracks_exact_and_modifier_first_state() {
    let profile = Profile {
        bindings: vec![
            Binding {
                stroke: stroke("f13"),
                operation: Operation::PushToTalk {
                    source: Some("1".to_owned()),
                },
            },
            Binding {
                stroke: stroke("control+f14"),
                operation: Operation::PushToTalk {
                    source: Some("2".to_owned()),
                },
            },
            Binding {
                stroke: stroke("f15"),
                operation: Operation::ToggleRecording,
            },
        ],
        ..Default::default()
    };
    let eng = engine(profile);

    // Nothing is active initially.
    assert!(!eng.matches_active_push_to_talk_release(&stroke("f13")));
    assert!(!eng.matches_active_push_to_talk_release(&stroke("control+f14")));
    assert!(!eng.matches_active_push_to_talk_release(&stroke("f14")));
    assert!(!eng.matches_active_push_to_talk_release(&stroke("f15")));

    // Press non-PTT binding: never marks PTT active.
    eng.dispatch(
        &KeyEvent {
            pressed: true,
            stroke: stroke("f15"),
        },
        &mut |_| {},
        &mut |_| {},
    )
    .unwrap();
    assert!(!eng.matches_active_push_to_talk_release(&stroke("f15")));

    // Press chord PTT binding: matches both exact and modifier-first release.
    eng.dispatch(
        &KeyEvent {
            pressed: true,
            stroke: stroke("control+f14"),
        },
        &mut |_| {},
        &mut |_| {},
    )
    .unwrap();
    assert!(eng.matches_active_push_to_talk_release(&stroke("control+f14")));
    assert!(eng.matches_active_push_to_talk_release(&stroke("f14")));
    assert!(!eng.matches_active_push_to_talk_release(&stroke("f13")));

    // Cancel clears active tracking; restore puts it back.
    eng.cancel_active_push_to_talk(&stroke("control+f14"));
    assert!(!eng.matches_active_push_to_talk_release(&stroke("control+f14")));
    eng.restore_active_push_to_talk(stroke("control+f14"));
    assert!(eng.matches_active_push_to_talk_release(&stroke("f14")));

    // Dispatching the release clears active tracking.
    eng.dispatch(
        &KeyEvent {
            pressed: false,
            stroke: stroke("f14"),
        },
        &mut |_| {},
        &mut |_| {},
    )
    .unwrap();
    assert!(!eng.matches_active_push_to_talk_release(&stroke("control+f14")));
    assert!(!eng.matches_active_push_to_talk_release(&stroke("f14")));
}

#[test]
fn unmatched_push_to_talk_release_does_not_fire() {
    let profile = Profile {
        bindings: vec![
            Binding {
                stroke: stroke("f13"),
                operation: Operation::PushToTalk {
                    source: Some("1".to_owned()),
                },
            },
            Binding {
                stroke: stroke("control+f14"),
                operation: Operation::PushToTalk {
                    source: Some("2".to_owned()),
                },
            },
        ],
        ..Default::default()
    };
    let eng = engine(profile);

    let run = |pressed: bool, text: &str| {
        let mut ops = Vec::new();
        let hit = eng
            .dispatch(
                &KeyEvent {
                    pressed,
                    stroke: stroke(text),
                },
                &mut |operation| ops.push(operation),
                &mut |_| {},
            )
            .unwrap();
        (hit, ops)
    };

    // Exact-stroke releases with no active push-to-talk must not match or emit.
    let (hit, ops) = run(false, "f13");
    assert!(hit.is_none());
    assert!(ops.is_empty());

    let (hit, ops) = run(false, "control+f14");
    assert!(hit.is_none());
    assert!(ops.is_empty());

    // Normal press -> release fires once; a second duplicate release must be a no-op.
    let (hit, ops) = run(true, "f13");
    assert_eq!(hit.unwrap().stroke, stroke("f13"));
    assert_eq!(
        ops,
        vec![Operation::PushToTalk {
            source: Some("1".to_owned()),
        }]
    );

    let (hit, ops) = run(false, "f13");
    assert_eq!(hit.unwrap().stroke, stroke("f13"));
    assert_eq!(
        ops,
        vec![Operation::PushToTalkEnd {
            source: Some("1".to_owned()),
        }]
    );

    let (hit, ops) = run(false, "f13");
    assert!(hit.is_none());
    assert!(ops.is_empty());

    // Canceling an active push-to-talk prevents a subsequent exact release from firing.
    let (_, _) = run(true, "control+f14");
    eng.cancel_active_push_to_talk(&stroke("control+f14"));
    let (hit, ops) = run(false, "control+f14");
    assert!(hit.is_none());
    assert!(ops.is_empty());
}
