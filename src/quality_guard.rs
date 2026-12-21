//! The per-shot quality guard and the closed-loop target-quality controller.
//!
//! Every shot of an encode carries four measurements after its pass: the
//! signal-to-noise ratio in decibels, the structural similarity, the banding
//! score and the perceptual distortion. The guard answers one question per
//! shot: does the shot meet the target quality, or does it need a bounded
//! bitrate or filter adjustment step? It answers from the measurements and
//! the product-owned bounds alone — never from a report, a test identifier or
//! a historical artifact — so the guard is a decision, not a gate on evidence.
//!
//! The closed loop runs each shot through bounded passes:
//!
//! - a shot that meets the target keeps its settings and stops;
//! - a shot below the target on signal quality raises its rate, and the size
//!   of the step comes from the material's own rate response: under the
//!   rate-distortion slope the product carries (three decibels per doubling
//!   of rate), a measurement G decibels below the target implies a rate
//!   multiplier of ten raised to G over ten, clamped to a bounded single
//!   step;
//! - a shot below the target on banding or distortion raises the deband
//!   filter by a fixed bounded step;
//! - when an axis fails twice in a row without gain, the controller switches
//!   to the other axis and learns from that failure;
//! - when a measurement falls back below the best seen, the controller
//!   returns the shot to the best settings; this is the recovery rule;
//! - when a shot converges after an escalation, the controller probes lower
//!   settings within a bounded number of probes and keeps the lowest that
//!   still meets the target; this is the reclaim rule and it keeps the rate
//!   compact;
//! - when neither axis has room left, or the pass budget runs out, the shot
//!   caps and the best measurement stands.
//!
//! The batch guard watches the worst tail: the worst `max(1, one percent
//! rounded up)` shots, ranked by the weighted quality score. The batch passes
//! only when every shot in the tail meets the target.
//!
//! The adoption rule decides whether a new encode of real material replaces
//! the held one: higher quality adopts; equal quality adopts only when the
//! candidate is faster; lower quality rejects.
//!
//! Every decision records a clean single-line receipt. The controller is
//! deterministic: the same measurements and the same bounds produce the same
//! decisions and the same receipts, with no model, no network and no external
//! program anywhere in the loop.

use std::cmp::Ordering;
use std::fmt;

/// The rate multiplier the guard never takes below, even when the measured
/// shortfall is tiny and the rate-distortion law would propose a smaller
/// step.
const RATE_STEP_FLOOR: f64 = 1.05;
/// The rate multiplier the guard never takes above in a single pass; a large
/// decibel shortfall is closed over several bounded passes instead.
const RATE_STEP_CEIL: f64 = 2.0;
/// The deband filter step, in hundredths of filter strength.
const FILTER_STEP_HUNDREDTHS: u32 = 10;
/// The number of consecutive no-gain observations on one axis that makes the
/// controller switch to the other axis.
const NO_GAIN_LIMIT: usize = 2;
/// The number of bounded lower-setting probes a converged shot may run.
const RECLAIM_PROBES: usize = 3;
/// Two quality scores this close are equal.
const QUALITY_EPS: f64 = 1e-9;

/// The axis constants: the rate axis and the filter axis.
const AXIS_RATE: usize = 0;
const AXIS_FILTER: usize = 1;

/// The weights of the quality score. The signal-to-noise ratio is carried
/// against a fifty-decibel full scale, which is effectively transparent; the
/// weights sum to one.
const WEIGHT_PSNR: f64 = 0.35;
const WEIGHT_SSIM: f64 = 0.30;
const WEIGHT_BANDING: f64 = 0.20;
const WEIGHT_DISTORTION: f64 = 0.15;
const PSNR_FULL_SCALE_DB: f64 = 50.0;

/// A clean single-line record of one guard decision.
#[derive(Clone, Debug)]
pub struct Receipt(String);

impl Receipt {
    /// Builds a receipt from any text; control characters and runs of
    /// whitespace collapse to single spaces so the record stays one line.
    pub fn new(text: &str) -> Self {
        let mut line = String::with_capacity(text.len());
        let mut pending_space = false;
        for ch in text.chars() {
            if ch.is_control() || ch.is_whitespace() {
                pending_space = true;
            } else {
                if pending_space && !line.is_empty() {
                    line.push(' ');
                }
                pending_space = false;
                line.push(ch);
            }
        }
        Receipt(line)
    }

    /// The receipt line.
    pub fn line(&self) -> &str {
        &self.0
    }
}

/// What one shot measured after one encode pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measurement {
    /// The peak signal-to-noise ratio in decibels; higher is better.
    pub psnr_db: f64,
    /// The structural similarity, a fraction between zero and one; higher is
    /// better.
    pub ssim: f64,
    /// The banding score, a fraction between zero and one; lower is better.
    pub banding: f64,
    /// The perceptual distortion, a fraction between zero and one; lower is
    /// better.
    pub distortion: f64,
}

impl Measurement {
    /// Builds a measurement, refusing values the guard cannot rank.
    pub fn new(psnr_db: f64, ssim: f64, banding: f64, distortion: f64) -> Result<Self, String> {
        if !psnr_db.is_finite() || psnr_db < 0.0 {
            return Err(format!(
                "a measurement carries a signal-to-noise ratio of {psnr_db}, which is not a finite decibel value at or above zero"
            ));
        }
        for (name, value) in [
            ("structural similarity", ssim),
            ("banding", banding),
            ("distortion", distortion),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "a measurement carries {name} of {value}, which is not a finite fraction between zero and one"
                ));
            }
        }
        Ok(Measurement {
            psnr_db,
            ssim,
            banding,
            distortion,
        })
    }
}

/// The quality floor every shot must reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    /// The signal-to-noise ratio floor in decibels.
    pub psnr_db: f64,
    /// The structural similarity floor.
    pub ssim: f64,
    /// The banding ceiling.
    pub banding: f64,
    /// The perceptual distortion ceiling.
    pub distortion: f64,
}

impl Target {
    /// Builds a target, refusing values the guard cannot compare against.
    pub fn new(psnr_db: f64, ssim: f64, banding: f64, distortion: f64) -> Result<Self, String> {
        if !psnr_db.is_finite() || psnr_db < 0.0 {
            return Err(format!(
                "the target carries a signal-to-noise ratio of {psnr_db}, which is not a finite decibel value at or above zero"
            ));
        }
        for (name, value) in [
            ("structural similarity", ssim),
            ("banding", banding),
            ("distortion", distortion),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(format!(
                    "the target carries {name} of {value}, which is not a finite fraction between zero and one"
                ));
            }
        }
        Ok(Target {
            psnr_db,
            ssim,
            banding,
            distortion,
        })
    }
}

/// The four numbers as one readable line, so a receipt names what it
/// measured and what it wanted without repeating the shape of the pair.
fn four_numbers(psnr_db: f64, ssim: f64, banding: f64, distortion: f64) -> String {
    format!(
        "{psnr_db:.1} dB, structural similarity {ssim:.2}, banding {banding:.2}, distortion {distortion:.2}"
    )
}

impl fmt::Display for Measurement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&four_numbers(
            self.psnr_db,
            self.ssim,
            self.banding,
            self.distortion,
        ))
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&four_numbers(
            self.psnr_db,
            self.ssim,
            self.banding,
            self.distortion,
        ))
    }
}

/// The encode settings the controller adjusts: the rate in kilobits per
/// second and the deband filter strength, a fraction carried in whole
/// hundredths.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The encode rate in kilobits per second.
    pub bitrate_kbps: u32,
    /// The deband filter strength between zero and one.
    pub deband: f64,
}

impl Settings {
    /// Builds a settings pair, refusing a zero rate and a filter strength
    /// outside zero to one; the strength is carried in whole hundredths.
    pub fn new(bitrate_kbps: u32, deband: f64) -> Result<Self, String> {
        if bitrate_kbps == 0 {
            return Err(
                "an encode step carries a rate of zero kilobits per second".to_string()
            );
        }
        if !deband.is_finite() || deband < 0.0 || deband > 1.0 {
            return Err(format!(
                "an encode step carries a deband filter strength of {deband}, which is not a finite fraction between zero and one"
            ));
        }
        Ok(Settings {
            bitrate_kbps,
            deband: (deband * 100.0).round() / 100.0,
        })
    }
}

/// One measurement that fell below the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shortfall {
    /// The signal-to-noise ratio fell below the floor.
    Psnr,
    /// The structural similarity fell below the floor.
    Ssim,
    /// The banding score rose above the ceiling.
    Banding,
    /// The perceptual distortion rose above the ceiling.
    Distortion,
}

impl Shortfall {
    /// The plain name of the shortfall, used in receipts.
    pub fn name(self) -> &'static str {
        match self {
            Shortfall::Psnr => "psnr",
            Shortfall::Ssim => "ssim",
            Shortfall::Banding => "banding",
            Shortfall::Distortion => "distortion",
        }
    }
}

/// The guard's answer for one shot: whether it meets the target and which
/// measurements fell short.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// True when every measurement meets the target.
    pub meets: bool,
    /// The measurements that fell short, in measurement order.
    pub shortfalls: Vec<Shortfall>,
}

/// Compares one measurement against the target and returns the verdict.
pub fn evaluate(measurement: &Measurement, target: &Target) -> Verdict {
    let mut shortfalls = Vec::new();
    if measurement.psnr_db < target.psnr_db {
        shortfalls.push(Shortfall::Psnr);
    }
    if measurement.ssim < target.ssim {
        shortfalls.push(Shortfall::Ssim);
    }
    if measurement.banding > target.banding {
        shortfalls.push(Shortfall::Banding);
    }
    if measurement.distortion > target.distortion {
        shortfalls.push(Shortfall::Distortion);
    }
    Verdict {
        meets: shortfalls.is_empty(),
        shortfalls,
    }
}

/// The weighted quality score of one measurement, in zero to one. The score
/// ranks shots for the worst tail and compares candidates for adoption.
pub fn quality(measurement: &Measurement) -> f64 {
    let psnr = (measurement.psnr_db / PSNR_FULL_SCALE_DB).clamp(0.0, 1.0);
    WEIGHT_PSNR * psnr
        + WEIGHT_SSIM * measurement.ssim
        + WEIGHT_BANDING * (1.0 - measurement.banding)
        + WEIGHT_DISTORTION * (1.0 - measurement.distortion)
}

fn shortfall_list(shortfalls: &[Shortfall]) -> String {
    shortfalls
        .iter()
        .map(|shortfall| shortfall.name())
        .collect::<Vec<&str>>()
        .join(", ")
}

/// The number of shots in the worst tail: one percent rounded up, at least
/// one shot whenever the batch holds any.
fn tail_size(count: usize) -> usize {
    if count == 0 {
        0
    } else {
        (count + 99) / 100
    }
}

/// The bounds the closed loop works within: the rate floor and ceiling in
/// kilobits per second, the deband filter ceiling, and the pass budget one
/// shot may spend.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// The rate floor the reclaim rule never spends below.
    pub min_bitrate_kbps: u32,
    /// The rate ceiling one shot may reach.
    pub max_bitrate_kbps: u32,
    /// The deband filter ceiling, carried in whole hundredths.
    pub max_deband: f64,
    /// The number of adjustment passes one shot may spend before it caps.
    pub max_passes: usize,
}

impl Bounds {
    /// Builds the bounds, refusing an empty range, a filter ceiling outside
    /// zero to one and a budget of zero passes.
    pub fn new(
        min_bitrate_kbps: u32,
        max_bitrate_kbps: u32,
        max_deband: f64,
        max_passes: usize,
    ) -> Result<Self, String> {
        if min_bitrate_kbps == 0 {
            return Err(
                "the guard floor carries a rate of zero kilobits per second".to_string()
            );
        }
        if max_bitrate_kbps < min_bitrate_kbps {
            return Err(format!(
                "the guard ceiling of {max_bitrate_kbps} kilobits per second sits below the floor of {min_bitrate_kbps}"
            ));
        }
        if !max_deband.is_finite() || max_deband < 0.0 || max_deband > 1.0 {
            return Err(format!(
                "the guard ceiling carries a deband filter strength of {max_deband}, which is not a finite fraction between zero and one"
            ));
        }
        if max_passes == 0 {
            return Err(
                "the guard allows zero passes, which can never answer a shortfall".to_string()
            );
        }
        Ok(Bounds {
            min_bitrate_kbps,
            max_bitrate_kbps,
            max_deband: (max_deband * 100.0).round() / 100.0,
            max_passes,
        })
    }
}

/// What the controller decided for one shot on one pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// The shot stands; nothing changes.
    Hold,
    /// The rate rises; the learned rate response sets the step.
    RaiseRate,
    /// The deband filter rises; the fixed step sets the step.
    RaiseFilter,
    /// The shot returns to the best settings seen.
    Restore,
}

/// The settings the next pass runs with, and the decision that chose them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// The settings for the next pass.
    pub settings: Settings,
    /// The decision the controller made.
    pub action: Action,
}

/// The best measurement a shot has produced, and the settings that produced
/// it.
#[derive(Clone, Copy)]
struct Best {
    settings: Settings,
    measurement: Measurement,
    score: f64,
}

/// One shot under guard: its name, its starting and current settings, its
/// latest measurement, its best measurement, the passes it has spent, the
/// learned no-gain counts, and its converged or capped state.
struct Shot {
    name: String,
    start: Settings,
    settings: Settings,
    measurement: Option<Measurement>,
    best: Option<Best>,
    passes: usize,
    no_gain: [usize; 2],
    last_axis: Option<usize>,
    converged: bool,
    capped: bool,
}

/// The per-shot quality guard and the closed-loop target-quality controller.
pub struct Guard {
    target: Target,
    bounds: Bounds,
    shots: Vec<Shot>,
    receipts: Vec<Receipt>,
}

impl Guard {
    /// Builds a guard for one target and one set of bounds.
    pub fn new(target: Target, bounds: Bounds) -> Result<Self, String> {
        Ok(Guard {
            target,
            bounds,
            shots: Vec::new(),
            receipts: Vec::new(),
        })
    }

    /// Registers one shot with its starting settings and returns its index.
    pub fn add_shot(&mut self, name: &str, settings: Settings) -> Result<usize, String> {
        let name = name.trim();
        if name.is_empty() {
            return Err("a shot carries no name".to_string());
        }
        let index = self.shots.len();
        self.shots.push(Shot {
            name: name.to_string(),
            start: settings,
            settings,
            measurement: None,
            best: None,
            passes: 0,
            no_gain: [0, 0],
            last_axis: None,
            converged: false,
            capped: false,
        });
        self.record(format!(
            "shot {} starts at {} kbps, deband {:.2}",
            name, settings.bitrate_kbps, settings.deband
        ));
        Ok(index)
    }

    /// Every receipt the guard has recorded, in order.
    pub fn receipts(&self) -> &[Receipt] {
        &self.receipts
    }

    /// Records one measurement for a shot and returns the verdict. The
    /// controller learns from the measurement: an improvement resets the
    /// learned no-gain counts and moves the best; anything else counts
    /// against the axis under test.
    pub fn observe(&mut self, shot: usize, measurement: &Measurement) -> Result<Verdict, String> {
        let (name, settings) = {
            let state = self.shot_at(shot)?;
            (state.name.clone(), state.settings)
        };
        let score = quality(measurement);
        let verdict = evaluate(measurement, &self.target);
        {
            let state = self.shot_at_mut(shot)?;
            state.measurement = Some(*measurement);
            let is_better = match state.best {
                None => true,
                Some(best) => score > best.score + QUALITY_EPS,
            };
            if is_better {
                state.no_gain = [0, 0];
                state.best = Some(Best {
                    settings,
                    measurement: *measurement,
                    score,
                });
            } else if let Some(axis) = state.last_axis {
                state.no_gain[axis] += 1;
            }
            if verdict.meets {
                state.converged = true;
            }
        }
        self.record(format!(
            "shot {} at {} kbps, deband {:.2}, measures {:.1} dB, {:.3} ssim, banding {:.2}, distortion {:.2}",
            name,
            settings.bitrate_kbps,
            settings.deband,
            measurement.psnr_db,
            measurement.ssim,
            measurement.banding,
            measurement.distortion
        ));
        Ok(verdict)
    }

    /// Decides the next bounded step for one shot and applies it. The shot
    /// must carry a measurement. A converged shot holds; a capped shot holds
    /// and the best measurement stands; a shot below the target raises the
    /// rate or the filter, switching axes when one fails without gain, and
    /// returns to the best settings when a measurement falls back.
    pub fn step(&mut self, shot: usize) -> Result<Step, String> {
        let name = self.shots.get(shot).ok_or_else(|| {
            format!("the batch holds no shot numbered {shot}")
        })?.name.clone();
        let best = self.shots[shot].best.ok_or_else(|| {
            format!("shot {name} carries no measurement yet")
        })?;
        if self.shots[shot].converged {
            let settings = self.shots[shot].settings;
            self.record(format!(
                "shot {} meets the target at {} kbps, deband {:.2}",
                name, settings.bitrate_kbps, settings.deband
            ));
            return Ok(Step {
                settings,
                action: Action::Hold,
            });
        }
        if self.shots[shot].capped {
            return Ok(self.cap(shot));
        }
        let latest = self.shots[shot]
            .measurement
            .ok_or_else(|| format!("shot {name} carries no measurement yet"))?;
        let verdict = evaluate(&latest, &self.target);
        let list = shortfall_list(&verdict.shortfalls);
        let rate_short = verdict
            .shortfalls
            .contains(&Shortfall::Psnr)
            || verdict.shortfalls.contains(&Shortfall::Ssim);
        let filter_short = verdict
            .shortfalls
            .contains(&Shortfall::Banding)
            || verdict.shortfalls.contains(&Shortfall::Distortion);
        let rate_room = self.shots[shot].settings.bitrate_kbps < self.bounds.max_bitrate_kbps;
        let filter_room = self.shots[shot].settings.deband < self.bounds.max_deband - 1e-9;

        // The recovery rule: a measurement that fell back below the best
        // returns the shot to the best settings.
        if best.score - quality(&latest) > QUALITY_EPS
            && self.shots[shot].settings != best.settings
        {
            let restored = best.settings;
            self.shots[shot].settings = restored;
            self.shots[shot].last_axis = None;
            self.shots[shot].passes += 1;
            self.record(format!(
                "shot {} returns to the best settings at {} kbps, deband {:.2}, after the measurement fell back",
                name, restored.bitrate_kbps, restored.deband
            ));
            return Ok(Step {
                settings: restored,
                action: Action::Restore,
            });
        }

        if self.shots[shot].passes >= self.bounds.max_passes {
            return Ok(self.cap(shot));
        }

        if rate_short {
            // The learned switch: when the rate axis failed twice without
            // gain and the filter has room, the filter is the remaining
            // lever.
            if self.shots[shot].no_gain[AXIS_RATE] >= NO_GAIN_LIMIT && filter_room {
                return Ok(self.raise_filter(shot, &list));
            }
            if rate_room {
                return Ok(self.raise_rate(shot, &latest, &list));
            }
            if filter_room {
                return Ok(self.raise_filter(shot, &list));
            }
            return Ok(self.cap(shot));
        }
        if filter_short {
            if self.shots[shot].no_gain[AXIS_FILTER] >= NO_GAIN_LIMIT && rate_room {
                return Ok(self.raise_rate(shot, &latest, &list));
            }
            if filter_room {
                return Ok(self.raise_filter(shot, &list));
            }
            if rate_room {
                return Ok(self.raise_rate(shot, &latest, &list));
            }
            return Ok(self.cap(shot));
        }
        // The measurement meets and the shot is not yet converged; the next
        // observation converges it.
        let settings = self.shots[shot].settings;
        Ok(Step {
            settings,
            action: Action::Hold,
        })
    }

    /// Runs the closed loop to convergence for every registered shot. The
    /// measure closure answers what one shot measures at one set of
    /// settings. The loop is bounded: every shot spends at most its pass
    /// budget, and a converged shot that was escalated is then reclaimed
    /// toward its starting settings within a bounded number of probes. The
    /// batch report carries the final state of every shot, the worst tail,
    /// and the batch receipt.
    pub fn converge(
        &mut self,
        measure: &mut impl FnMut(usize, &Settings) -> Measurement,
    ) -> Result<BatchReport, String> {
        if self.shots.is_empty() {
            return Err("the batch holds no shots to guard".to_string());
        }
        let mut rounds = 0usize;
        loop {
            let mut active = 0usize;
            for shot in 0..self.shots.len() {
                if self.shots[shot].converged || self.shots[shot].capped {
                    continue;
                }
                active += 1;
                let settings = self.shots[shot].settings;
                let measurement = measure(shot, &settings);
                let verdict = self.observe(shot, &measurement)?;
                if verdict.meets {
                    self.step(shot)?;
                } else if self.shots[shot].passes >= self.bounds.max_passes {
                    self.cap(shot);
                } else {
                    self.step(shot)?;
                }
            }
            if active == 0 {
                break;
            }
            rounds += 1;
            // The pass budget bounds every shot, so this bound can only be
            // reached by a logic fault; it keeps the loop honest regardless.
            if rounds > self.bounds.max_passes + RECLAIM_PROBES + 2 {
                break;
            }
        }
        for shot in 0..self.shots.len() {
            let escalated = self.shots[shot].converged
                && self.shots[shot].passes > 0
                && self.shots[shot].settings != self.shots[shot].start;
            if escalated {
                self.reclaim(shot, measure)?;
            }
        }
        self.report(rounds)
    }

    fn report(&mut self, rounds: usize) -> Result<BatchReport, String> {
        let mut shots = Vec::with_capacity(self.shots.len());
        let mut scored: Vec<(f64, usize)> = Vec::with_capacity(self.shots.len());
        for (index, state) in self.shots.iter().enumerate() {
            let (settings, measurement) = if state.capped {
                let best = state
                    .best
                    .as_ref()
                    .ok_or_else(|| format!("shot {} capped without a best", state.name))?;
                (best.settings, best.measurement)
            } else {
                let measurement = state
                    .measurement
                    .ok_or_else(|| format!("shot {} carries no measurement", state.name))?;
                (state.settings, measurement)
            };
            let meets = evaluate(&measurement, &self.target).meets;
            scored.push((quality(&measurement), index));
            shots.push(ShotReport {
                name: state.name.clone(),
                settings,
                measurement,
                meets,
                capped: state.capped,
                passes: state.passes,
            });
        }
        scored.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(Ordering::Equal)
                .then(a.1.cmp(&b.1))
        });
        let tail_len = tail_size(self.shots.len());
        let tail: Vec<String> = scored
            .iter()
            .take(tail_len)
            .map(|(_, index)| shots[*index].name.clone())
            .collect();
        let tail_meets = scored
            .iter()
            .take(tail_len)
            .all(|(_, index)| shots[*index].meets);
        let receipt = if tail_meets {
            Receipt::new(&format!(
                "the batch guard passes: every shot in the worst tail meets the target after {rounds} rounds"
            ))
        } else {
            Receipt::new(&format!(
                "the batch guard holds: {} fall short in the worst tail after {rounds} rounds",
                tail.join(", ")
            ))
        };
        Ok(BatchReport {
            shots,
            rounds,
            tail,
            tail_meets,
            receipt,
        })
    }

    /// The bounded reclaim: probe lower settings between the starting
    /// settings and the current ones, and keep the lowest that still meets
    /// the target. The probes never spend below the rate floor.
    fn reclaim(
        &mut self,
        shot: usize,
        measure: &mut impl FnMut(usize, &Settings) -> Measurement,
    ) -> Result<(), String> {
        let name = self.shots[shot].name.clone();
        let mut probes = 0usize;
        while probes < RECLAIM_PROBES {
            let (start, current) = {
                let state = &self.shots[shot];
                (state.start, state.settings)
            };
            if current == start {
                break;
            }
            let candidate_bitrate = (start.bitrate_kbps
                + (current.bitrate_kbps - start.bitrate_kbps) / 2)
                .max(self.bounds.min_bitrate_kbps);
            let candidate_deband = {
                let start_hundredths = (start.deband * 100.0).round() as i64;
                let current_hundredths = (current.deband * 100.0).round() as i64;
                (start_hundredths + (current_hundredths - start_hundredths) / 2) as f64 / 100.0
            };
            let candidate = Settings {
                bitrate_kbps: candidate_bitrate,
                deband: candidate_deband,
            };
            // The measurement that stands at the settings the shot keeps,
            // so a failed probe does not overwrite it.
            let kept_measurement = self.shots[shot].measurement;
            let measurement = measure(shot, &candidate);
            let verdict = self.observe(shot, &measurement)?;
            self.shots[shot].passes += 1;
            if verdict.meets {
                self.shots[shot].settings = candidate;
                self.record(format!(
                    "shot {} reclaims the rate to {} kbps, deband {:.2}, and still meets the target",
                    name, candidate_bitrate, candidate_deband
                ));
                probes += 1;
            } else {
                self.shots[shot].measurement = kept_measurement;
                self.record(format!(
                    "shot {} stops reclaiming: the step down to {} kbps, deband {:.2}, fell short",
                    name, candidate_bitrate, candidate_deband
                ));
                break;
            }
        }
        Ok(())
    }

    /// Caps one shot: the best measurement stands and the settings return to
    /// the ones that produced it.
    fn cap(&mut self, shot: usize) -> Step {
        let name = self.shots[shot].name.clone();
        let passes = self.shots[shot].passes;
        let best_settings = self.shots[shot].best.map(|best| best.settings);
        if let Some(settings) = best_settings {
            self.shots[shot].settings = settings;
        }
        self.shots[shot].capped = true;
        let settings = self.shots[shot].settings;
        self.record(format!(
            "shot {} holds at {} kbps, deband {:.2}, after {passes} passes; the best measurement stands",
            name, settings.bitrate_kbps, settings.deband
        ));
        Step {
            settings,
            action: Action::Hold,
        }
    }

    /// Raises the rate by the step the material's own rate response implies,
    /// clamped to a bounded single step and the rate ceiling.
    fn raise_rate(&mut self, shot: usize, latest: &Measurement, list: &str) -> Step {
        let name = self.shots[shot].name.clone();
        let old = self.shots[shot].settings.bitrate_kbps;
        let gain_db = (self.target.psnr_db - latest.psnr_db).max(0.0);
        let multiplier = if gain_db > 0.0 {
            10f64.powf(gain_db / 10.0)
        } else {
            RATE_STEP_FLOOR
        };
        let multiplier = multiplier.clamp(RATE_STEP_FLOOR, RATE_STEP_CEIL);
        let scaled = (old as f64 * multiplier).ceil();
        let next = (scaled.min(self.bounds.max_bitrate_kbps as f64)) as u32;
        let next = next.max(old.saturating_add(1)).min(self.bounds.max_bitrate_kbps);
        self.shots[shot].settings.bitrate_kbps = next;
        self.shots[shot].last_axis = Some(AXIS_RATE);
        self.shots[shot].passes += 1;
        self.record(format!(
            "shot {} raises the rate from {old} kbps to {next} kbps for the {list} shortfall",
            name
        ));
        Step {
            settings: self.shots[shot].settings,
            action: Action::RaiseRate,
        }
    }

    /// Raises the deband filter by the fixed step, up to the filter ceiling.
    fn raise_filter(&mut self, shot: usize, list: &str) -> Step {
        let name = self.shots[shot].name.clone();
        let current = (self.shots[shot].settings.deband * 100.0).round() as u32;
        let ceiling = (self.bounds.max_deband * 100.0).round() as u32;
        let next = (current + FILTER_STEP_HUNDREDTHS).min(ceiling) as f64 / 100.0;
        self.shots[shot].settings.deband = next;
        self.shots[shot].last_axis = Some(AXIS_FILTER);
        self.shots[shot].passes += 1;
        self.record(format!(
            "shot {} raises the deband filter to {next:.2} for the {list} shortfall",
            name
        ));
        Step {
            settings: self.shots[shot].settings,
            action: Action::RaiseFilter,
        }
    }

    fn record(&mut self, text: String) {
        self.receipts.push(Receipt::new(&text));
    }

    fn shot_at(&self, shot: usize) -> Result<&Shot, String> {
        self.shots
            .get(shot)
            .ok_or_else(|| format!("the batch holds no shot numbered {shot}"))
    }

    fn shot_at_mut(&mut self, shot: usize) -> Result<&mut Shot, String> {
        self.shots
            .get_mut(shot)
            .ok_or_else(|| format!("the batch holds no shot numbered {shot}"))
    }
}

/// The final state of one guarded shot.
#[derive(Clone, Debug)]
pub struct ShotReport {
    /// The shot name.
    pub name: String,
    /// The settings the shot stands at.
    pub settings: Settings,
    /// The measurement the shot stands at: the best one when the shot
    /// capped, the latest one otherwise.
    pub measurement: Measurement,
    /// Whether the standing measurement meets the target.
    pub meets: bool,
    /// Whether the shot capped without reaching the target.
    pub capped: bool,
    /// The passes the shot spent.
    pub passes: usize,
}

/// The result of one guarded batch: the final state of every shot, the
/// number of rounds the loop ran, the worst tail, whether the tail meets,
/// and the batch receipt.
#[derive(Clone, Debug)]
pub struct BatchReport {
    /// The final state of every shot, in registration order.
    pub shots: Vec<ShotReport>,
    /// The number of observe-and-adjust rounds the loop ran.
    pub rounds: usize,
    /// The names of the worst tail, worst first.
    pub tail: Vec<String>,
    /// Whether every shot in the worst tail meets the target.
    pub tail_meets: bool,
    /// The batch receipt.
    pub receipt: Receipt,
}

/// One encode of real material, offered for adoption: what it measured and
/// how long the encode took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// What the encode measured.
    pub measurement: Measurement,
    /// How long the encode took, in milliseconds.
    pub encode_ms: u64,
}

/// The adoption decision for one candidate against the held encode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Adoption {
    /// The candidate replaces the held encode.
    Adopted {
        /// Why the candidate is adopted.
        reason: &'static str,
    },
    /// The candidate does not replace the held encode.
    Rejected {
        /// Why the candidate is rejected.
        reason: &'static str,
    },
}

impl Adoption {
    /// Whether the candidate is adopted.
    pub fn adopted(&self) -> bool {
        matches!(self, Adoption::Adopted { .. })
    }

    /// Why the decision went the way it did.
    pub fn reason(&self) -> &str {
        match self {
            Adoption::Adopted { reason } | Adoption::Rejected { reason } => reason,
        }
    }
}

/// The real-material adoption rule: a candidate of higher quality is
/// adopted; a candidate of equal quality is adopted only when it is faster;
/// a candidate of lower quality is rejected. Quality is the weighted score;
/// equal means within the comparison epsilon.
pub fn adopt(candidate: &Candidate, incumbent: &Candidate) -> Adoption {
    let candidate_quality = quality(&candidate.measurement);
    let incumbent_quality = quality(&incumbent.measurement);
    if candidate_quality > incumbent_quality + QUALITY_EPS {
        Adoption::Adopted {
            reason: "higher quality",
        }
    } else if candidate_quality < incumbent_quality - QUALITY_EPS {
        Adoption::Rejected {
            reason: "lower quality",
        }
    } else if candidate.encode_ms < incumbent.encode_ms {
        Adoption::Adopted {
            reason: "equal quality and faster",
        }
    } else {
        Adoption::Rejected {
            reason: "equal quality and not faster",
        }
    }
}


// ---------------------------------------------------------------------------
// the floors a delivery is judged against
// ---------------------------------------------------------------------------

/// The four floors a delivered picture is measured against, read from the
/// settings registry.
///
/// The command line, the service and the panel all read these same four
/// floors, so one delivery receives one judgement wherever it is asked
/// for. A floor the registry refuses is refused here rather than replaced
/// with a built-in number.
pub fn target_from(
    settings: &crate::settings_registry::SettingsRegistry,
) -> Result<Target, String> {
    let floor = |key: &str| {
        settings
            .get_float(key)
            .map_err(|e| format!("{key}: {e}"))
    };
    Ok(Target::new(
        floor("quality.psnr_floor")?,
        floor("quality.ssim_floor")?,
        floor("quality.banding_ceiling")?,
        floor("quality.distortion_ceiling")?,
    )?)
}
