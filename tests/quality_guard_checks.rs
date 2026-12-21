//! Quality guard checks.
//!
//! These checks drive the per-shot quality guard and its closed-loop
//! controller over deterministic measurement models and prove: hard shots
//! escalate rate and filter cleanly while easy shots stay compact; the loop
//! terminates within the bounded passes; reclaim keeps a converged shot
//! compact; the worst tail is the guard and holds in both directions; the
//! adoption rule adopts higher quality, adopts equal quality only when
//! faster, and rejects lower quality; the receipts are single-line and
//! reproducible; and the inputs are validated.

#[path = "../src/settings_registry.rs"]
mod settings_registry;

#[path = "../src/quality_guard.rs"]
mod quality_guard;

use quality_guard::{
    adopt, evaluate, Action, Bounds, Candidate, Guard, Measurement, Settings, Target,
};

fn measurement(psnr_db: f64, ssim: f64, banding: f64, distortion: f64) -> Measurement {
    Measurement::new(psnr_db, ssim, banding, distortion).expect("the check measurement is valid")
}

fn target() -> Target {
    Target::new(40.0, 0.93, 0.15, 0.20).expect("the check target is valid")
}

fn bounds() -> Bounds {
    Bounds::new(4_000, 64_000, 0.80, 12).expect("the check bounds are valid")
}

fn log2(value: f64) -> f64 {
    value.ln() / std::f64::consts::LN_2
}

fn receipt_lines(guard: &Guard) -> Vec<String> {
    guard
        .receipts()
        .iter()
        .map(|receipt| receipt.line().to_string())
        .collect()
}

#[test]
fn hard_shots_escalate_rate_and_filter_while_easy_shots_stay_compact() {
    // The hard material answers rate with three decibels per doubling and
    // answers the deband filter with a linear reduction of banding; the easy
    // material already meets the target at the starting settings.
    let mut guard = Guard::new(target(), bounds()).expect("the guard is valid");
    let hard = guard
        .add_shot("hard", Settings::new(8_000, 0.0).expect("the settings are valid"))
        .expect("the shot registers");
    let easy = guard
        .add_shot("easy", Settings::new(8_000, 0.0).expect("the settings are valid"))
        .expect("the shot registers");
    assert_eq!(hard, 0);
    assert_eq!(easy, 1);

    let mut measure = |shot: usize, settings: &Settings| -> Measurement {
        let doublings = log2(settings.bitrate_kbps as f64 / 8_000.0);
        if shot == 0 {
            measurement(
                32.0 + 3.0 * doublings,
                0.85 + 0.03 * doublings + 0.02 * settings.deband,
                (0.50 - 0.55 * settings.deband).max(0.02),
                (0.40 - 0.30 * settings.deband - 0.02 * doublings).max(0.02),
            )
        } else {
            measurement(45.0, 0.96, 0.05, 0.10)
        }
    };

    let report = guard
        .converge(&mut measure)
        .expect("the batch converges within the bounded passes");

    let hard_report = &report.shots[hard];
    assert!(hard_report.meets, "the hard shot reaches the target");
    assert!(!hard_report.capped, "the hard shot converges, it does not cap");
    assert!(hard_report.passes >= 1, "the hard shot escalates");
    assert!(
        hard_report.passes <= 12,
        "the hard shot stays within the pass budget"
    );
    assert!(
        hard_report.settings.bitrate_kbps > 8_000,
        "the hard shot escalates the rate"
    );
    assert!(
        hard_report.settings.deband > 0.0,
        "the hard shot escalates the deband filter"
    );
    assert!(
        hard_report.settings.bitrate_kbps <= 64_000 && hard_report.settings.deband <= 0.80,
        "the escalation stays inside the bounds"
    );
    assert!(
        evaluate(&hard_report.measurement, &target()).meets,
        "the standing measurement meets the target"
    );

    let easy_report = &report.shots[easy];
    assert!(easy_report.meets, "the easy shot meets the target");
    assert_eq!(easy_report.passes, 0, "the easy shot is never adjusted");
    assert_eq!(easy_report.settings.bitrate_kbps, 8_000);
    assert_eq!(easy_report.settings.deband, 0.0);

    assert!(report.tail_meets, "the worst tail meets the target");
    assert_eq!(report.tail, vec!["hard".to_string()]);
    assert!(report.receipt.line().contains("passes"));

    let lines = receipt_lines(&guard);
    assert!(
        lines.iter().any(|line| line.contains("raises the rate from 8000 kbps")),
        "the rate escalation is receipted"
    );
    assert!(
        lines.iter().any(|line| line.contains("raises the deband filter")),
        "the filter escalation is receipted"
    );
    assert!(
        lines.iter().any(|line| line.contains("meets the target at")),
        "the convergence is receipted"
    );
    assert!(
        lines.iter().all(|line| !line.contains('\n') && !line.is_empty()),
        "every receipt is one clean line"
    );
}

#[test]
fn convergence_terminates_within_the_bounded_passes() {
    // The hopeless material never answers: the same measurement at every
    // setting. The loop must stop at the pass budget and the best
    // measurement must stand.
    let mut guard = Guard::new(
        target(),
        Bounds::new(4_000, 64_000, 0.80, 5).expect("the bounds are valid"),
    )
    .expect("the guard is valid");
    guard
        .add_shot("hopeless", Settings::new(8_000, 0.0).expect("the settings are valid"))
        .expect("the shot registers");

    let mut measure = |_shot: usize, _settings: &Settings| measurement(36.0, 0.88, 0.30, 0.35);
    let report = guard
        .converge(&mut measure)
        .expect("the bounded loop terminates");

    let shot = &report.shots[0];
    assert!(shot.capped, "the hopeless shot caps");
    assert!(!shot.meets, "the hopeless shot never reaches the target");
    assert_eq!(shot.passes, 5, "the pass budget is spent exactly");
    assert!(
        report.rounds <= 6,
        "the loop runs at most one round past the pass budget"
    );
    assert_eq!(
        shot.settings.bitrate_kbps, 8_000,
        "the settings return to the best"
    );
    assert_eq!(shot.settings.deband, 0.0);
    assert!(!report.tail_meets);
    assert_eq!(report.tail, vec!["hopeless".to_string()]);
    assert!(report.receipt.line().contains("holds"));

    let lines = receipt_lines(&guard);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("the best measurement stands")),
        "the capped shot receipted its best measurement"
    );
}

#[test]
fn reclaim_keeps_a_converged_shot_compact() {
    // The stepped material meets the target from twenty megabits upward;
    // after the escalation the controller probes downward and keeps the
    // lowest meeting rate instead of the highest one it ever ran.
    let mut guard = Guard::new(target(), bounds()).expect("the guard is valid");
    guard
        .add_shot("stepped", Settings::new(8_000, 0.0).expect("the settings are valid"))
        .expect("the shot registers");

    let mut measure = |_shot: usize, settings: &Settings| -> Measurement {
        if settings.bitrate_kbps >= 20_000 {
            measurement(41.0, 0.94, 0.10, 0.15)
        } else {
            measurement(35.0, 0.88, 0.10, 0.15)
        }
    };
    let report = guard
        .converge(&mut measure)
        .expect("the batch converges");

    let shot = &report.shots[0];
    assert!(shot.meets, "the shot meets the target");
    assert!(!shot.capped);
    assert_eq!(
        shot.settings.bitrate_kbps, 20_000,
        "the reclaim keeps the lowest meeting probe"
    );

    let lines = receipt_lines(&guard);
    assert!(
        lines
            .iter()
            .any(|line| line.contains("reclaims the rate to 20000 kbps")),
        "the kept reclaim is receipted"
    );
    assert!(
        lines.iter().any(|line| line.contains("stops reclaiming")),
        "the failed reclaim is receipted"
    );
}

#[test]
fn the_adoption_rule_adopts_higher_quality_and_rejects_lower() {
    let incumbent = Candidate {
        measurement: measurement(38.0, 0.90, 0.20, 0.25),
        encode_ms: 1_200,
    };

    let better = Candidate {
        measurement: measurement(42.0, 0.94, 0.12, 0.15),
        encode_ms: 5_000,
    };
    let decision = adopt(&better, &incumbent);
    assert!(decision.adopted(), "higher quality adopts");
    assert_eq!(decision.reason(), "higher quality");

    let slower_but_better = Candidate {
        measurement: measurement(41.0, 0.93, 0.14, 0.16),
        encode_ms: 9_000,
    };
    let decision = adopt(&slower_but_better, &incumbent);
    assert!(decision.adopted(), "quality outranks speed");
    assert_eq!(decision.reason(), "higher quality");

    let equal_faster = Candidate {
        measurement: measurement(38.0, 0.90, 0.20, 0.25),
        encode_ms: 900,
    };
    let decision = adopt(&equal_faster, &incumbent);
    assert!(decision.adopted(), "equal quality adopts only when faster");
    assert_eq!(decision.reason(), "equal quality and faster");

    let equal_same_time = Candidate {
        measurement: measurement(38.0, 0.90, 0.20, 0.25),
        encode_ms: 1_200,
    };
    let decision = adopt(&equal_same_time, &incumbent);
    assert!(!decision.adopted(), "equal speed is not faster");
    assert_eq!(decision.reason(), "equal quality and not faster");

    let equal_slower = Candidate {
        measurement: measurement(38.0, 0.90, 0.20, 0.25),
        encode_ms: 1_500,
    };
    let decision = adopt(&equal_slower, &incumbent);
    assert!(!decision.adopted());
    assert_eq!(decision.reason(), "equal quality and not faster");

    let worse = Candidate {
        measurement: measurement(36.0, 0.88, 0.22, 0.28),
        encode_ms: 300,
    };
    let decision = adopt(&worse, &incumbent);
    assert!(!decision.adopted(), "lower quality rejects");
    assert_eq!(decision.reason(), "lower quality");
}

#[test]
fn the_worst_tail_is_the_guard_and_it_holds_in_both_directions() {
    // One hundred fifty meeting shots: the tail is the two worst, and the
    // batch passes.
    let mut guard = Guard::new(target(), bounds()).expect("the guard is valid");
    for index in 0..150 {
        guard
            .add_shot(
                &format!("shot-{index:03}"),
                Settings::new(8_000, 0.0).expect("the settings are valid"),
            )
            .expect("the shot registers");
    }
    let mut meet = |_shot: usize, _settings: &Settings| measurement(45.0, 0.96, 0.05, 0.10);
    let report = guard
        .converge(&mut meet)
        .expect("the batch converges");
    assert!(report.tail_meets, "an all-meeting batch passes");
    assert_eq!(report.tail.len(), 2, "one percent of 150 rounds up to two");

    // One hopeless shot among fifty: it is the worst, and the tail holds.
    let mut guard = Guard::new(target(), bounds()).expect("the guard is valid");
    for index in 0..49 {
        guard
            .add_shot(
                &format!("shot-{index:03}"),
                Settings::new(8_000, 0.0).expect("the settings are valid"),
            )
            .expect("the shot registers");
    }
    guard
        .add_shot("hopeless", Settings::new(8_000, 0.0).expect("the settings are valid"))
        .expect("the shot registers");
    let mut mixed = |shot: usize, _settings: &Settings| -> Measurement {
        if shot == 49 {
            measurement(36.0, 0.88, 0.30, 0.35)
        } else {
            measurement(45.0, 0.96, 0.05, 0.10)
        }
    };
    let report = guard
        .converge(&mut mixed)
        .expect("the bounded loop terminates");
    assert!(!report.tail_meets, "a short shot in the tail holds the batch");
    assert_eq!(report.tail, vec!["hopeless".to_string()]);
    assert!(report.receipt.line().contains("holds"));
}

#[test]
fn receipts_are_single_line_and_reproducible() {
    let run = || {
        let mut guard = Guard::new(target(), bounds()).expect("the guard is valid");
        guard
            .add_shot("hard", Settings::new(8_000, 0.0).expect("the settings are valid"))
            .expect("the shot registers");
        guard
            .add_shot("easy", Settings::new(8_000, 0.0).expect("the settings are valid"))
            .expect("the shot registers");
        let mut measure = |shot: usize, settings: &Settings| -> Measurement {
            let doublings = log2(settings.bitrate_kbps as f64 / 8_000.0);
            if shot == 0 {
                measurement(
                    32.0 + 3.0 * doublings,
                    0.85 + 0.03 * doublings + 0.02 * settings.deband,
                    (0.50 - 0.55 * settings.deband).max(0.02),
                    (0.40 - 0.30 * settings.deband - 0.02 * doublings).max(0.02),
                )
            } else {
                measurement(45.0, 0.96, 0.05, 0.10)
            }
        };
        let report = guard.converge(&mut measure).expect("the batch converges");
        (report.receipt.line().to_string(), receipt_lines(&guard))
    };
    let first = run();
    let second = run();
    assert_eq!(first, second, "the same inputs produce the same receipts");
    assert!(!first.1.is_empty(), "the run recorded receipts");
    assert!(
        first
            .1
            .iter()
            .all(|line| !line.contains('\n') && !line.is_empty()),
        "every receipt is one clean line"
    );
}

#[test]
fn the_inputs_are_validated() {
    assert!(Measurement::new(f64::NAN, 0.9, 0.1, 0.1).is_err());
    assert!(Measurement::new(-1.0, 0.9, 0.1, 0.1).is_err());
    assert!(Measurement::new(40.0, 1.5, 0.1, 0.1).is_err());
    assert!(Measurement::new(40.0, 0.9, -0.1, 0.1).is_err());
    assert!(Measurement::new(40.0, 0.9, 0.1, f64::INFINITY).is_err());
    assert!(Target::new(40.0, 0.93, 0.15, 0.20).is_ok());
    assert!(Settings::new(0, 0.0).is_err());
    assert!(Settings::new(8_000, 1.2).is_err());
    assert!(Settings::new(8_000, -0.1).is_err());
    assert!(Bounds::new(9_000, 8_000, 0.80, 5).is_err());
    assert!(Bounds::new(4_000, 64_000, 0.80, 0).is_err());
    assert!(Bounds::new(4_000, 64_000, 1.5, 5).is_err());

    let mut guard = Guard::new(target(), bounds()).expect("the guard is valid");
    assert!(guard.add_shot("", Settings::new(8_000, 0.0).expect("valid")).is_err());
    assert!(guard.add_shot("   ", Settings::new(8_000, 0.0).expect("valid")).is_err());
    assert!(guard.step(0).is_err(), "a shot with no measurement cannot step");
    assert!(
        guard.observe(9, &measurement(40.0, 0.93, 0.15, 0.20)).is_err(),
        "an unknown shot index is refused"
    );
    guard
        .add_shot("named", Settings::new(8_000, 0.0).expect("valid"))
        .expect("the shot registers");
    let verdict = guard
        .observe(0, &measurement(45.0, 0.96, 0.05, 0.10))
        .expect("the observation is recorded");
    assert!(verdict.meets);
    let step = guard.step(0).expect("the converged shot steps");
    assert_eq!(step.action, Action::Hold);
    assert_eq!(step.settings.bitrate_kbps, 8_000);

    let verdict = evaluate(
        &measurement(30.0, 0.80, 0.50, 0.50),
        &target(),
    );
    assert!(!verdict.meets);
    assert_eq!(verdict.shortfalls.len(), 4);
}

/// The target the guard judges against is the one the settings store holds:
/// the built-in floors ship with the product, and a store that holds
/// different floors answers with them.
#[test]
fn the_target_reads_the_floors_the_settings_store_holds() {
    let registry = settings_registry::SettingsRegistry::new();
    let target = quality_guard::target_from(&registry).expect("the default target is valid");
    assert_eq!(target.psnr_db, 38.0);
    assert_eq!(target.ssim, 0.9);
    assert_eq!(target.banding, 0.25);
    assert_eq!(target.distortion, 0.35);

    let mut registry = settings_registry::SettingsRegistry::new();
    registry
        .set_user(
            "quality.psnr_floor",
            settings_registry::SettingValue::Float(42.0),
        )
        .expect("the floor is accepted");
    registry
        .set_user(
            "quality.ssim_floor",
            settings_registry::SettingValue::Float(0.95),
        )
        .expect("the floor is accepted");
    registry
        .set_user(
            "quality.banding_ceiling",
            settings_registry::SettingValue::Float(0.10),
        )
        .expect("the ceiling is accepted");
    registry
        .set_user(
            "quality.distortion_ceiling",
            settings_registry::SettingValue::Float(0.20),
        )
        .expect("the ceiling is accepted");
    let target = quality_guard::target_from(&registry).expect("the saved target is valid");
    assert_eq!(target.psnr_db, 42.0);
    assert_eq!(target.ssim, 0.95);
    assert_eq!(target.banding, 0.10);
    assert_eq!(target.distortion, 0.20);
}

/// A value the registry refuses never enters the store, so it never reaches
/// the target either.
#[test]
fn a_floor_the_registry_refuses_never_reaches_the_target() {
    let mut registry = settings_registry::SettingsRegistry::new();
    assert!(
        registry
            .set_user(
                "quality.psnr_floor",
                settings_registry::SettingValue::Float(-1.0),
            )
            .is_err(),
        "a negative psnr floor is refused"
    );
    assert!(
        registry
            .set_user(
                "quality.ssim_floor",
                settings_registry::SettingValue::Float(1.5),
            )
            .is_err(),
        "a fraction outside zero and one is refused"
    );
    let target = quality_guard::target_from(&registry).expect("the default target");
    assert_eq!(target.psnr_db, 38.0);
    assert_eq!(target.ssim, 0.9);
}

/// The measurement and the target print as one clean line each, so a receipt
/// carries the four numbers without a second source of truth.
#[test]
fn the_measurement_and_target_print_as_one_clean_line() {
    let measurement = measurement(36.4, 0.881, 0.30, 0.35);
    let target = Target::new(38.0, 0.9, 0.25, 0.35).unwrap();
    let line = format!("the quality guard: {measurement} against {target}");
    assert!(line.contains("36.4 dB, structural similarity 0.88, banding 0.30, distortion 0.35"));
    assert!(line.contains("38.0 dB, structural similarity 0.90, banding 0.25, distortion 0.35"));
    assert!(!line.contains('\n'));
}