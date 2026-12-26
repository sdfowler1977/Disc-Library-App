//! Optical drive health telemetry and analysis.
//!
//! Records deterministic read telemetry from a disc surface - sector retry
//! outcomes and per-window read rate samples - and derives retry statistics,
//! a read rate and jitter profile, a bad-sector region heatmap, a splice-gap
//! audit and ranked care advice. Every figure is exact integer arithmetic over
//! the recorded data: no clock, entropy, floating point or external program
//! enters the analysis, and results never depend on the order in which
//! observations were recorded.

use std::collections::BTreeMap;

pub type R<T> = Result<T, String>;

/// The number of radial region bins the bad-sector heatmap is divided into.
pub const HEATMAP_BINS: usize = 32;

/// Retry rate per mille of reads that puts the disc on Watch.
const WATCH_RETRY_PERMILLE: u64 = 25;
/// Retry rate per mille of reads that puts the disc on Degraded.
const DEGRADED_RETRY_PERMILLE: u64 = 100;
/// Retry rate per mille of reads that puts the disc on Failing.
const FAILING_RETRY_PERMILLE: u64 = 250;
/// Failure rate per mille of reads that puts the disc on Watch.
const WATCH_FAILURE_PERMILLE: u64 = 5;
/// Failure rate per mille of reads that puts the disc on Degraded.
const DEGRADED_FAILURE_PERMILLE: u64 = 25;
/// Failure rate per mille of reads that puts the disc on Failing.
const FAILING_FAILURE_PERMILLE: u64 = 100;
/// Rate jitter per mille of the mean that puts the disc on Watch.
const WATCH_JITTER_PERMILLE: u64 = 100;
/// Rate jitter per mille of the mean that puts the disc on Degraded and
/// triggers the slow-down advice.
const DEGRADED_JITTER_PERMILLE: u64 = 300;
/// A second-half slowdown of this many per mille triggers the slow-down
/// advice.
const SLOWDOWN_PERMILLE: u64 = 250;
/// The attempt count at which the retry window advice fires.
const RETRY_WINDOW_ATTEMPTS: u64 = 8;
/// The retried-sector count below which a retry concentration cannot be
/// localized to one region.
const LOCALIZED_RETRY_MIN_SECTORS: u64 = 16;
/// The unreadable-sector count at which the damage advice fires on volume
/// alone.
const DAMAGE_FAILED_SECTORS: u64 = 4096;
/// The largest splice gap still called Small.
const GAP_SMALL_MAX: u64 = 8;
/// The largest splice gap still called Medium.
const GAP_MEDIUM_MAX: u64 = 64;
/// The largest splice gap still called Large.
const GAP_LARGE_MAX: u64 = 512;
/// The largest failed-sector count still called Trace in a heatmap bin.
const BIN_TRACE_MAX: u64 = 4;
/// The largest failed-sector count still called Light in a heatmap bin.
const BIN_LIGHT_MAX: u64 = 32;
/// The largest failed-sector count still called Heavy in a heatmap bin.
const BIN_HEAVY_MAX: u64 = 128;

/// Result of one read request against the disc surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadOutcome {
    /// The first attempt returned the data.
    FirstPass,
    /// The data was recovered after one or more retries.
    Retried,
    /// The range was unreadable and was skipped or spliced.
    Failed,
}

/// One recorded read request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadObservation {
    /// First logical block address of the request.
    pub sector: u64,
    /// Number of sectors the request covered.
    pub sectors: u32,
    /// Attempts made; a first-pass read makes exactly one.
    pub attempts: u64,
    pub outcome: ReadOutcome,
}

/// One measured read window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RateSample {
    /// First logical block address of the window.
    pub sector: u64,
    /// Sectors read in the window.
    pub sectors: u32,
    /// Measured duration of the window in microseconds.
    pub elapsed_micros: u64,
}

/// Deterministic aggregation of recorded sector retry telemetry.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RetryStatistics {
    pub reads: u64,
    pub sectors_read: u64,
    pub sectors_failed: u64,
    pub sectors_retried: u64,
    pub first_pass_reads: u64,
    pub retried_reads: u64,
    pub failed_reads: u64,
    /// Total retry events: the sum of attempts minus one over all reads.
    pub retries: u64,
    pub max_attempts: u64,
    /// The sector with the most attempts; the lowest sector on a tie.
    pub worst_sector: Option<u64>,
    /// Attempts-count histogram, sorted by attempt count.
    pub attempts: Vec<(u64, u64)>,
    /// Retried reads per mille of recorded reads.
    pub retry_permille: u64,
    /// Failed reads per mille of recorded reads.
    pub failure_permille: u64,
}

/// Deterministic rate and jitter profile of recorded read windows. Rates are
/// expressed in milli-sectors per second so every figure stays an exact
/// integer.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RateProfile {
    pub samples: u64,
    pub total_sectors: u64,
    pub total_micros: u64,
    /// The mean of the per-sample rates, truncated.
    pub mean_rate_milli: u64,
    /// Total sectors over total time, truncated.
    pub throughput_milli: u64,
    pub min_rate_milli: u64,
    pub max_rate_milli: u64,
    /// The standard deviation of the per-sample rates, measured from the
    /// truncated mean.
    pub jitter_milli: u64,
    /// The jitter as a per-mille fraction of the mean rate.
    pub jitter_permille: u64,
    /// How much slower the second half of the address-ordered reads runs
    /// than the first half, in per mille. Zero when the second half is not
    /// slower.
    pub slowdown_permille: u64,
    /// The slowest recorded window; the earliest sector on a rate tie.
    pub slowest: Option<RateSample>,
}

/// Severity of one heatmap region bin, from its failed-sector count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BinSeverity {
    Clear,
    Trace,
    Light,
    Heavy,
    Severe,
}

/// One radial region bin of the heatmap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeatBin {
    pub index: usize,
    pub start_sector: u64,
    pub end_sector: u64,
    /// Sectors of every recorded read that fall inside the bin.
    pub sectors: u64,
    pub failed_sectors: u64,
    pub retried_sectors: u64,
    pub severity: BinSeverity,
}

/// Bad-sector and retry density across the recorded address range. An empty
/// session yields thirty-two clear bins over an empty address range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionHeatmap {
    pub base_sector: u64,
    pub span: u64,
    pub bins: Vec<HeatBin>,
}

impl RegionHeatmap {
    /// A deterministic plain-text rendering: one row per bin plus a severity
    /// strip.
    pub fn render(&self) -> String {
        let mut out = String::new();
        if self.span == 0 {
            out.push_str("region heatmap: 32 bins over an empty range\n");
        } else {
            out.push_str(&format!(
                "region heatmap: {} bins over LBA {}..{}\n",
                HEATMAP_BINS,
                self.base_sector,
                self.base_sector + self.span - 1
            ));
        }
        out.push_str("bin   range               covered  failed  retried  severity\n");
        for bin in &self.bins {
            out.push_str(&format!(
                "{:02}   {:<21} {:<9} {:<7} {:<8} {}\n",
                bin.index,
                format!("{}..{}", bin.start_sector, bin.end_sector),
                bin.sectors,
                bin.failed_sectors,
                bin.retried_sectors,
                bin_severity_name(bin.severity)
            ));
        }
        out.push_str(&format!(
            "severity strip: {}\n",
            self.bins
                .iter()
                .map(|bin| match bin.severity {
                    BinSeverity::Clear => '.',
                    BinSeverity::Trace => ':',
                    BinSeverity::Light => '-',
                    BinSeverity::Heavy => '+',
                    BinSeverity::Severe => '#',
                })
                .collect::<String>()
        ));
        out
    }
}

/// Severity of one splice gap, from the number of consecutive unreadable
/// sectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GapSeverity {
    Small,
    Medium,
    Large,
    Critical,
}

/// One run of consecutive unreadable sectors left as a hole in the read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpliceGap {
    /// First unreadable sector of the run.
    pub start: u64,
    /// Last unreadable sector of the run, inclusive.
    pub end: u64,
    /// Number of consecutive unreadable sectors.
    pub length: u64,
    pub severity: GapSeverity,
}

/// Audit of every splice gap left by failed reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpliceGapAudit {
    /// Every merged run, sorted by start sector.
    pub gaps: Vec<SpliceGap>,
    pub total_failed_sectors: u64,
    /// The longest run; the earliest start on a length tie.
    pub longest: Option<SpliceGap>,
}

/// Overall disc condition derived from the recorded telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DiscCondition {
    Unmeasured,
    Sound,
    Watch,
    Degraded,
    Failing,
    Unavailable,
}

/// The part of the product a care action addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CareArea {
    Disc,
    Drive,
    ReadPolicy,
}

/// One ranked care action for the operator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CareAdvice {
    /// 1 is the most urgent action.
    pub priority: u8,
    pub area: CareArea,
    pub summary: String,
    pub detail: String,
}

/// Sectors per second in milli-units, from a window size and duration.
fn rate_milli(sectors: u32, elapsed_micros: u64) -> u64 {
    u64::from(sectors) * 1_000_000_000 / elapsed_micros
}

/// Ceiling of `numerator / denominator` for a positive denominator.
fn ceil_div(numerator: u128, denominator: u128) -> u128 {
    (numerator + denominator - 1) / denominator
}

/// Exact integer square root (floor) by digit-by-digit restoration.
fn integer_sqrt(mut value: u128) -> u128 {
    if value == 0 {
        return 0;
    }
    let mut bit = 1u128 << 126;
    while bit > value {
        bit >>= 2;
    }
    let mut result = 0u128;
    while bit != 0 {
        if value >= result + bit {
            value -= result + bit;
            result = (result >> 1) + bit;
        } else {
            result >>= 1;
        }
        bit >>= 2;
    }
    result
}

/// The heatmap bin a sector falls into.
fn bin_index(sector: u64, base: u64, span: u64) -> usize {
    let scaled = (u128::from(sector) - u128::from(base)) * HEATMAP_BINS as u128
        / u128::from(span);
    scaled.min(HEATMAP_BINS as u128 - 1) as usize
}

/// Severity of a heatmap bin from its failed-sector count.
fn bin_severity(failed: u64) -> BinSeverity {
    if failed == 0 {
        BinSeverity::Clear
    } else if failed <= BIN_TRACE_MAX {
        BinSeverity::Trace
    } else if failed <= BIN_LIGHT_MAX {
        BinSeverity::Light
    } else if failed <= BIN_HEAVY_MAX {
        BinSeverity::Heavy
    } else {
        BinSeverity::Severe
    }
}

/// Severity of a splice gap from its length.
fn gap_severity(length: u64) -> GapSeverity {
    if length <= GAP_SMALL_MAX {
        GapSeverity::Small
    } else if length <= GAP_MEDIUM_MAX {
        GapSeverity::Medium
    } else if length <= GAP_LARGE_MAX {
        GapSeverity::Large
    } else {
        GapSeverity::Critical
    }
}

/// The condition tier a per-mille figure reaches. The failing bound may be
/// passed above every reachable value when the figure never reaches Failing.
fn tier_for(value: u64, watch: u64, degraded: u64, failing: u64) -> DiscCondition {
    if value >= failing {
        DiscCondition::Failing
    } else if value >= degraded {
        DiscCondition::Degraded
    } else if value >= watch {
        DiscCondition::Watch
    } else {
        DiscCondition::Sound
    }
}

/// Lower-case display name of a condition tier.
pub fn condition_name(condition: DiscCondition) -> &'static str {
    match condition {
        DiscCondition::Unmeasured => "unmeasured",
        DiscCondition::Sound => "sound",
        DiscCondition::Watch => "watch",
        DiscCondition::Degraded => "degraded",
        DiscCondition::Failing => "failing",
        DiscCondition::Unavailable => "unavailable",
    }
}

/// Lower-case display name of a gap severity.
fn gap_severity_name(severity: GapSeverity) -> &'static str {
    match severity {
        GapSeverity::Small => "small",
        GapSeverity::Medium => "medium",
        GapSeverity::Large => "large",
        GapSeverity::Critical => "critical",
    }
}

/// Lower-case display name of a bin severity.
fn bin_severity_name(severity: BinSeverity) -> &'static str {
    match severity {
        BinSeverity::Clear => "clear",
        BinSeverity::Trace => "trace",
        BinSeverity::Light => "light",
        BinSeverity::Heavy => "heavy",
        BinSeverity::Severe => "severe",
    }
}

/// Lower-case display name of a care area.
fn care_area_name(area: CareArea) -> &'static str {
    match area {
        CareArea::Disc => "disc",
        CareArea::Drive => "drive",
        CareArea::ReadPolicy => "read policy",
    }
}

/// A session of recorded disc read telemetry and the analyses derived from
/// it.
#[derive(Debug, Clone, Default)]
pub struct DriveHealth {
    observations: Vec<ReadObservation>,
    samples: Vec<RateSample>,
}

impl DriveHealth {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one read request. The observation must be internally
    /// consistent: a first-pass read makes one attempt, a retried read makes
    /// two or more, and a failed read records the attempts it spent.
    pub fn record_read(&mut self, observation: ReadObservation) -> R<()> {
        if observation.sectors == 0 {
            return Err("a read observation must cover at least one sector".into());
        }
        if observation.attempts == 0 {
            return Err("a read observation needs at least one attempt".into());
        }
        match observation.outcome {
            ReadOutcome::FirstPass if observation.attempts != 1 => {
                return Err("a first-pass read makes exactly one attempt".into())
            }
            ReadOutcome::Retried if observation.attempts < 2 => {
                return Err("a retried read needs at least two attempts".into())
            }
            _ => {}
        }
        if observation
            .sector
            .checked_add(u64::from(observation.sectors) - 1)
            .is_none()
        {
            return Err("a read observation overflows the address space".into());
        }
        self.observations.push(observation);
        Ok(())
    }

    /// Record one measured read window.
    pub fn record_rate_sample(&mut self, sample: RateSample) -> R<()> {
        if sample.sectors == 0 {
            return Err("a rate sample must cover at least one sector".into());
        }
        if sample.elapsed_micros == 0 {
            return Err("a rate sample needs a positive duration".into());
        }
        self.samples.push(sample);
        Ok(())
    }

    /// Deterministic aggregation of every recorded read.
    pub fn retry_statistics(&self) -> RetryStatistics {
        let mut stats = RetryStatistics::default();
        let mut histogram = BTreeMap::new();
        let mut worst: Option<(u64, u64)> = None;
        for observation in &self.observations {
            stats.reads += 1;
            *histogram.entry(observation.attempts).or_insert(0) += 1;
            stats.retries = stats.retries.saturating_add(observation.attempts - 1);
            stats.max_attempts = stats.max_attempts.max(observation.attempts);
            let more = match worst {
                Some(current) => observation.attempts > current.0
                    || (observation.attempts == current.0 && observation.sector < current.1),
                None => true,
            };
            if more {
                worst = Some((observation.attempts, observation.sector));
            }
            match observation.outcome {
                ReadOutcome::FirstPass => stats.first_pass_reads += 1,
                ReadOutcome::Retried => {
                    stats.retried_reads += 1;
                    stats.sectors_retried += u64::from(observation.sectors);
                }
                ReadOutcome::Failed => {
                    stats.failed_reads += 1;
                    stats.sectors_failed += u64::from(observation.sectors);
                }
            }
            if observation.outcome != ReadOutcome::Failed {
                stats.sectors_read += u64::from(observation.sectors);
            }
        }
        stats.worst_sector = worst.map(|(_, sector)| sector);
        stats.attempts = histogram.into_iter().collect();
        if stats.reads > 0 {
            stats.retry_permille = stats.retried_reads * 1000 / stats.reads;
            stats.failure_permille = stats.failed_reads * 1000 / stats.reads;
        }
        stats
    }

    /// Deterministic rate and jitter profile of every recorded read window.
    /// The profile is a function of the recorded multiset alone: samples are
    /// fully ordered before any figure is taken.
    pub fn rate_profile(&self) -> RateProfile {
        let mut profile = RateProfile::default();
        if self.samples.is_empty() {
            return profile;
        }
        let mut rates: Vec<(u64, RateSample)> = self
            .samples
            .iter()
            .map(|sample| (rate_milli(sample.sectors, sample.elapsed_micros), *sample))
            .collect();
        rates.sort_by_key(|(rate, sample)| {
            (*rate, sample.sector, sample.elapsed_micros, sample.sectors)
        });
        let count = rates.len() as u64;
        profile.samples = count;
        profile.total_sectors = self.samples.iter().map(|s| u64::from(s.sectors)).sum();
        profile.total_micros = self.samples.iter().map(|s| s.elapsed_micros).sum();
        let mean = rates.iter().map(|(rate, _)| *rate).sum::<u64>() / count;
        profile.mean_rate_milli = mean;
        profile.throughput_milli =
            profile.total_sectors * 1_000_000_000 / profile.total_micros;
        profile.min_rate_milli = rates[0].0;
        profile.max_rate_milli = rates.last().expect("sorted rates").0;
        profile.slowest = Some(rates[0].1);
        // Deviations are measured from the truncated mean so every figure is
        // an exact integer on every platform.
        let variance: u128 = rates
            .iter()
            .map(|(rate, _)| {
                let deviation = i128::from(*rate) - i128::from(mean);
                (deviation * deviation) as u128
            })
            .sum::<u128>()
            / u128::from(count);
        profile.jitter_milli = integer_sqrt(variance) as u64;
        if mean > 0 {
            profile.jitter_permille = profile.jitter_milli * 1000 / mean;
        }
        // Drift: compare the first and second halves of the address-ordered
        // reads, so the figure stays a function of the recorded multiset
        // alone. A single sample has no halves.
        rates.sort_by_key(|(_, sample)| {
            (sample.sector, sample.elapsed_micros, sample.sectors)
        });
        let half = rates.len() / 2;
        if half > 0 {
            let first_mean = rates[..half].iter().map(|(rate, _)| *rate).sum::<u64>()
                / half as u64;
            let second_mean = rates[half..].iter().map(|(rate, _)| *rate).sum::<u64>()
                / (rates.len() - half) as u64;
            if second_mean < first_mean && first_mean > 0 {
                profile.slowdown_permille = (first_mean - second_mean) * 1000 / first_mean;
            }
        }
        profile
    }

    /// Bad-sector and retry density across the recorded address range. Every
    /// sector of every recorded read is attributed to the bin that contains
    /// it, so a request that straddles a bin boundary is counted exactly.
    pub fn region_heatmap(&self) -> RegionHeatmap {
        let mut heatmap = RegionHeatmap {
            base_sector: 0,
            span: 0,
            bins: vec![
                HeatBin {
                    index: 0,
                    start_sector: 0,
                    end_sector: 0,
                    sectors: 0,
                    failed_sectors: 0,
                    retried_sectors: 0,
                    severity: BinSeverity::Clear,
                };
                HEATMAP_BINS
            ],
        };
        if self.observations.is_empty() {
            return heatmap;
        }
        let base = self.observations.iter().map(|o| o.sector).min().expect("reads");
        let last = self
            .observations
            .iter()
            .map(|o| o.sector + u64::from(o.sectors) - 1)
            .max()
            .expect("reads");
        let span = last.saturating_sub(base).saturating_add(1);
        heatmap.base_sector = base;
        heatmap.span = span;
        for (index, bin) in heatmap.bins.iter_mut().enumerate() {
            bin.index = index;
            bin.start_sector = base.saturating_add(
                ceil_div(index as u128 * u128::from(span), HEATMAP_BINS as u128) as u64,
            );
            bin.end_sector = base.saturating_add(
                ceil_div((index + 1) as u128 * u128::from(span), HEATMAP_BINS as u128) as u64,
            ) - 1;
        }
        let mut covered = vec![0u64; HEATMAP_BINS];
        let mut failed = vec![0u64; HEATMAP_BINS];
        let mut retried = vec![0u64; HEATMAP_BINS];
        for observation in &self.observations {
            for offset in 0..u64::from(observation.sectors) {
                let bin = bin_index(observation.sector + offset, base, span);
                covered[bin] += 1;
                match observation.outcome {
                    ReadOutcome::Failed => failed[bin] += 1,
                    ReadOutcome::Retried => retried[bin] += 1,
                    ReadOutcome::FirstPass => {}
                }
            }
        }
        for (index, bin) in heatmap.bins.iter_mut().enumerate() {
            bin.sectors = covered[index];
            bin.failed_sectors = failed[index];
            bin.retried_sectors = retried[index];
            bin.severity = bin_severity(failed[index]);
        }
        heatmap
    }

    /// Every run of consecutive unreadable sectors, merged and audited. Runs
    /// that overlap or touch are merged; a single readable sector between two
    /// runs keeps them apart.
    pub fn splice_gap_audit(&self) -> SpliceGapAudit {
        let mut runs: Vec<(u64, u64)> = self
            .observations
            .iter()
            .filter(|o| o.outcome == ReadOutcome::Failed)
            .map(|o| (o.sector, o.sector + u64::from(o.sectors) - 1))
            .collect();
        runs.sort();
        let mut merged: Vec<(u64, u64)> = Vec::new();
        for (start, end) in runs {
            match merged.last_mut() {
                Some(last) if start <= last.1.saturating_add(1) => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        let mut audit = SpliceGapAudit {
            gaps: merged
                .into_iter()
                .map(|(start, end)| {
                    let length = end - start + 1;
                    SpliceGap {
                        start,
                        end,
                        length,
                        severity: gap_severity(length),
                    }
                })
                .collect(),
            total_failed_sectors: 0,
            longest: None,
        };
        for gap in &audit.gaps {
            audit.total_failed_sectors += gap.length;
        }
        audit.longest = audit
            .gaps
            .iter()
            .max_by_key(|gap| (gap.length, std::cmp::Reverse(gap.start)))
            .cloned();
        audit
    }

    /// Overall disc condition derived from every recorded figure: the worst
    /// tier reached by any single measure. A session with no recorded reads
    /// or rate samples is unmeasured rather than sound.
    pub fn condition(&self) -> DiscCondition {
        let retry = self.retry_statistics();
        let profile = self.rate_profile();
        if retry.reads == 0 && profile.samples == 0 {
            return DiscCondition::Unmeasured;
        }
        let gaps = self.splice_gap_audit();
        let mut tier = DiscCondition::Sound;
        tier = tier.max(tier_for(
            retry.retry_permille,
            WATCH_RETRY_PERMILLE,
            DEGRADED_RETRY_PERMILLE,
            FAILING_RETRY_PERMILLE,
        ));
        tier = tier.max(tier_for(
            retry.failure_permille,
            WATCH_FAILURE_PERMILLE,
            DEGRADED_FAILURE_PERMILLE,
            FAILING_FAILURE_PERMILLE,
        ));
        tier = tier.max(tier_for(
            profile.jitter_permille,
            WATCH_JITTER_PERMILLE,
            DEGRADED_JITTER_PERMILLE,
            u64::MAX,
        ));
        tier = tier.max(tier_for(
            profile.slowdown_permille,
            u64::MAX,
            SLOWDOWN_PERMILLE,
            u64::MAX,
        ));
        if let Some(longest) = &gaps.longest {
            tier = tier.max(match longest.severity {
                GapSeverity::Small => DiscCondition::Sound,
                GapSeverity::Medium => DiscCondition::Watch,
                GapSeverity::Large => DiscCondition::Degraded,
                GapSeverity::Critical => DiscCondition::Failing,
            });
        }
        tier
    }

    /// Ranked care actions derived from the recorded figures. Each rule is a
    /// pure function of the analysis outputs, so the same telemetry always
    /// yields the same advice in the same order.
    pub fn care_advice(&self) -> Vec<CareAdvice> {
        let retry = self.retry_statistics();
        let profile = self.rate_profile();
        let heatmap = self.region_heatmap();
        let gaps = self.splice_gap_audit();
        let mut advice = Vec::new();

        let damaged = retry.failure_permille >= FAILING_FAILURE_PERMILLE
            || gaps
                .longest
                .as_ref()
                .is_some_and(|gap| gap.severity == GapSeverity::Critical)
            || retry.sectors_failed >= DAMAGE_FAILED_SECTORS;
        if damaged {
            let longest = gaps
                .longest
                .as_ref()
                .expect("every trigger above leaves at least one failed read");
            advice.push(CareAdvice {
                priority: 1,
                area: CareArea::Disc,
                summary: "Inspect the disc for physical damage".into(),
                detail: format!(
                    "The disc lost {} of {} recorded reads ({} per mille) and the longest unreadable run is {} consecutive sectors at LBA {}..{}. Inspect the surface for scratches or delamination and read the disc again; if the run grows, replace the disc.",
                    retry.failed_reads,
                    retry.reads,
                    retry.failure_permille,
                    longest.length,
                    longest.start,
                    longest.end
                ),
            });
        }

        let top_retried = heatmap
            .bins
            .iter()
            .map(|bin| bin.retried_sectors)
            .max()
            .unwrap_or(0);
        let localized = retry.sectors_retried >= LOCALIZED_RETRY_MIN_SECTORS
            && top_retried.saturating_mul(2) > retry.sectors_retried;
        if localized {
            let bin = heatmap
                .bins
                .iter()
                .enumerate()
                .find(|(_, bin)| bin.retried_sectors == top_retried)
                .map(|(index, _)| index)
                .unwrap_or(0);
            advice.push(CareAdvice {
                priority: 2,
                area: CareArea::Disc,
                summary: "Clean the disc surface".into(),
                detail: format!(
                    "Retries concentrate in one region: heatmap bin {} holds {} of {} retried sectors, which points to a localized smudge or scratch rather than overall wear. Clean radially from the center outward and read the disc again.",
                    bin, top_retried, retry.sectors_retried
                ),
            });
        }

        if profile.jitter_permille >= DEGRADED_JITTER_PERMILLE
            || profile.slowdown_permille >= SLOWDOWN_PERMILLE
        {
            let mut detail = String::new();
            if profile.jitter_permille >= DEGRADED_JITTER_PERMILLE {
                detail.push_str(&format!(
                    "Read rate varies widely across the disc: jitter is {} per mille of the mean. ",
                    profile.jitter_permille
                ));
            }
            if profile.slowdown_permille >= SLOWDOWN_PERMILLE {
                detail.push_str(&format!(
                    "The second half of the recorded read order runs {} per mille slower than the first half. ",
                    profile.slowdown_permille
                ));
            }
            detail.push_str(
                "Lower the drive speed so each sector gets longer integration time, then read again.",
            );
            advice.push(CareAdvice {
                priority: 3,
                area: CareArea::ReadPolicy,
                summary: "Slow the read speed".into(),
                detail,
            });
        }

        if retry.max_attempts >= RETRY_WINDOW_ATTEMPTS
            || retry.retry_permille >= DEGRADED_RETRY_PERMILLE
        {
            advice.push(CareAdvice {
                priority: 4,
                area: CareArea::ReadPolicy,
                summary: "Widen the retry window".into(),
                detail: format!(
                    "Sectors need up to {} read attempts and retries reach {} per mille of reads. Raise the per-sector retry budget and add a short pause between attempts so the drive can re-lock focus before failing a sector.",
                    retry.max_attempts, retry.retry_permille
                ),
            });
        }

        if retry.retry_permille >= WATCH_RETRY_PERMILLE
            && !localized
            && profile.jitter_permille < DEGRADED_JITTER_PERMILLE
            && profile.slowdown_permille < SLOWDOWN_PERMILLE
        {
            advice.push(CareAdvice {
                priority: 5,
                area: CareArea::Drive,
                summary: "Compare against a known-good disc".into(),
                detail: format!(
                    "Retries are spread across the whole disc ({} per mille of reads) without a single damaged region, which points to lens ageing or a marginal disc rather than one bad spot. Read a known-good disc on the same drive before deciding between cleaning and drive service.",
                    retry.retry_permille
                ),
            });
        }

        advice
    }

    /// A deterministic plain-text report of every analysis.
    pub fn render_report(&self) -> String {
        self.render_report_with_condition(self.condition())
    }

    /// A deterministic plain-text report with an explicit condition header,
    /// used when a scan fault prevented any sectors from being measured.
    pub fn render_report_with_condition(&self, condition: DiscCondition) -> String {
        let retry = self.retry_statistics();
        let profile = self.rate_profile();
        let heatmap = self.region_heatmap();
        let gaps = self.splice_gap_audit();
        let advice = self.care_advice();
        let mut out = String::new();
        out.push_str("drive health report\n");
        out.push_str(&format!(
            "condition: {}\n",
            condition_name(condition)
        ));
        out.push_str("sector retry statistics\n");
        out.push_str(&format!(
            "  reads {}  first pass {}  retried {}  failed {}\n",
            retry.reads, retry.first_pass_reads, retry.retried_reads, retry.failed_reads
        ));
        out.push_str(&format!(
            "  sectors read {}  sectors failed {}  retries {}\n",
            retry.sectors_read, retry.sectors_failed, retry.retries
        ));
        let worst = match retry.worst_sector {
            Some(sector) => sector.to_string(),
            None => "none".to_string(),
        };
        out.push_str(&format!(
            "  max attempts {}  worst sector {}\n",
            retry.max_attempts, worst
        ));
        out.push_str(&format!(
            "  retry rate {} per mille  failure rate {} per mille\n",
            retry.retry_permille, retry.failure_permille
        ));
        if !retry.attempts.is_empty() {
            out.push_str("  attempts histogram\n");
            for (attempts, count) in &retry.attempts {
                out.push_str(&format!("    {attempts} x{count}\n"));
            }
        }
        out.push_str("read rate profile\n");
        out.push_str(&format!(
            "  samples {}  sectors {}  mean {} milli-sectors per second\n",
            profile.samples, profile.total_sectors, profile.mean_rate_milli
        ));
        out.push_str(&format!(
            "  throughput {} milli-sectors per second  min {}  max {}\n",
            profile.throughput_milli, profile.min_rate_milli, profile.max_rate_milli
        ));
        out.push_str(&format!(
            "  jitter {} per mille  slowdown {} per mille\n",
            profile.jitter_permille, profile.slowdown_permille
        ));
        match &profile.slowest {
            Some(sample) => out.push_str(&format!(
                "  slowest window: sector {}, {} sectors in {} us\n",
                sample.sector, sample.sectors, sample.elapsed_micros
            )),
            None => out.push_str("  slowest window: none\n"),
        }
        out.push_str(&heatmap.render());
        out.push_str("splice gaps\n");
        match &gaps.longest {
            Some(longest) => out.push_str(&format!(
                "  {} gaps  {} failed sectors  longest {} sectors at {}..{} ({})\n",
                gaps.gaps.len(),
                gaps.total_failed_sectors,
                longest.length,
                longest.start,
                longest.end,
                gap_severity_name(longest.severity)
            )),
            None => out.push_str("  no splice gaps\n"),
        }
        out.push_str("care advice\n");
        if advice.is_empty() {
            out.push_str("  no care actions indicated\n");
        }
        for action in &advice {
            out.push_str(&format!(
                "  {}. [{}] {} - {}\n",
                action.priority,
                care_area_name(action.area),
                action.summary,
                action.detail
            ));
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Live drive telemetry
// ---------------------------------------------------------------------------

/// The number of bytes one logical sector of an optical disc holds.
pub const SECTOR_BYTES: u64 = 2048;

/// The number of sectors one health read covers. A read is the unit the
/// drive is asked for at once, so a read error names the sectors the drive
/// refused together.
pub const HEALTH_WINDOW_SECTORS: u32 = 32;

/// The number of sectors one rate sample covers.
pub const RATE_WINDOW_SECTORS: u32 = 512;

/// The number of attempts one read is given before it counts as failed.
pub const DEFAULT_READ_ATTEMPTS: u64 = 3;

/// One optical drive the product can measure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriveDevice {
    /// The drive's platform name.
    pub name: String,
    /// The path the drive is reached through.
    pub root: std::path::PathBuf,
    /// The label the platform reports for the medium in the drive.
    pub label: String,
    /// The kind of disc the platform reports, when it reports one.
    pub kind: String,
}

/// One optical drive the platform reports.
///
/// The drives are the real optical drives the operating system knows about;
/// no drive is invented and none is reported when the machine has none.
pub fn drive_devices() -> Vec<DriveDevice> {
    crate::disc::drives()
        .into_iter()
        .map(|drive| DriveDevice {
            name: drive.root.display().to_string(),
            root: drive.root,
            label: drive.label,
            kind: drive.kind,
        })
        .collect()
}

/// Resolve one caller-supplied path against the platform's enumerated optical
/// drives. Non-optical block devices, character devices and ordinary folders
/// are refused so they are never opened as optical media.
pub fn resolve_optical_drive(root: &std::path::Path) -> R<DriveDevice> {
    let devices = drive_devices();

    #[cfg(windows)]
    {
        let letter_of = |path: &std::path::Path| -> Option<char> {
            let text = path.to_string_lossy();
            let trimmed = text
                .strip_prefix(r"\\.\")
                .or_else(|| text.strip_prefix(r"\\?\"))
                .unwrap_or(&text);
            let bytes = trimmed.as_bytes();
            let is_root = bytes.len() == 2
                || (bytes.len() == 3 && (bytes[2] == b'\\' || bytes[2] == b'/'));
            if is_root && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
                Some(bytes[0].to_ascii_uppercase() as char)
            } else {
                None
            }
        };
        if let Some(want) = letter_of(root) {
            if let Some(found) = devices
                .into_iter()
                .find(|device| letter_of(&device.root) == Some(want))
            {
                return Ok(found);
            }
        }
        if !root.exists() {
            return Err(format!("{}: the drive path does not exist", root.display()));
        }
        return Err(format!(
            "{}: not an optical drive (no matching optical drive enumerated)",
            root.display()
        ));
    }

    #[cfg(not(windows))]
    if !root.exists() {
        return Err(format!("{}: the drive path does not exist", root.display()));
    }
    #[cfg(not(windows))]
    let canon = std::fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf());

    #[cfg(target_os = "linux")]
    {
        let optical_mounts = linux_optical_mounts();
        let is_optical_block = |path: &std::path::Path| -> bool {
            let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            if !resolved.starts_with("/dev/") {
                return false;
            }
            let Some(name) = resolved.file_name() else {
                return false;
            };
            std::fs::read_to_string(
                std::path::Path::new("/sys/class/block")
                    .join(name)
                    .join("device/type"),
            )
            .is_ok_and(|kind| kind.trim() == "5")
        };

        for device in &devices {
            let dev_canon =
                std::fs::canonicalize(&device.root).unwrap_or_else(|_| device.root.clone());
            if device.root == root || dev_canon == canon {
                let backing_optical = is_optical_block(&dev_canon)
                    || optical_mounts.iter().any(|(_, mount)| mount == &dev_canon);
                if backing_optical {
                    return Ok(device.clone());
                }
            }
        }
        if is_optical_block(&canon) {
            if let Some((_, mount)) = optical_mounts.iter().find(|(dev, _)| dev == &canon) {
                if let Some(found) = devices.iter().find(|d| {
                    std::fs::canonicalize(&d.root).unwrap_or_else(|_| d.root.clone()) == *mount
                }) {
                    return Ok(DriveDevice {
                        name: canon.display().to_string(),
                        root: canon,
                        label: found.label.clone(),
                        kind: found.kind.clone(),
                    });
                }
            }
            return Ok(DriveDevice {
                name: canon.display().to_string(),
                root: canon,
                label: String::new(),
                kind: String::new(),
            });
        }
        if let Some((_, mount)) = optical_mounts.iter().find(|(dev, _)| dev == &canon) {
            if let Some(found) = devices.iter().find(|d| {
                std::fs::canonicalize(&d.root).unwrap_or_else(|_| d.root.clone()) == *mount
            }) {
                return Ok(DriveDevice {
                    name: canon.display().to_string(),
                    root: canon,
                    label: found.label.clone(),
                    kind: found.kind.clone(),
                });
            }
            return Ok(DriveDevice {
                name: canon.display().to_string(),
                root: canon,
                label: String::new(),
                kind: String::new(),
            });
        }
        return Err(format!(
            "{}: not an optical drive (no matching optical drive enumerated)",
            root.display()
        ));
    }

    #[cfg(all(not(windows), not(target_os = "linux")))]
    {
        for device in devices {
            let dev_canon =
                std::fs::canonicalize(&device.root).unwrap_or_else(|_| device.root.clone());
            if device.root == root || dev_canon == canon {
                return Ok(device);
            }
        }
        Err(format!(
            "{}: not an optical drive (no matching optical drive enumerated)",
            root.display()
        ))
    }
}

#[cfg(target_os = "linux")]
fn linux_optical_mounts() -> Vec<(std::path::PathBuf, std::path::PathBuf)> {
    let unescape = |text: &str| {
        std::path::PathBuf::from(
            text.replace("\\040", " ")
                .replace("\\011", "\t")
                .replace("\\134", "\\"),
        )
    };
    std::fs::read_to_string("/proc/self/mounts")
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let dev = unescape(fields.next()?);
            let mount = unescape(fields.next()?);
            let fstype = fields.next()?;
            if dev.starts_with("/dev/") && matches!(fstype, "iso9660" | "udf" | "fuse.udf") {
                let dev = std::fs::canonicalize(&dev).unwrap_or(dev);
                let mount = std::fs::canonicalize(&mount).unwrap_or(mount);
                Some((dev, mount))
            } else {
                None
            }
        })
        .collect()
}

/// The outcome of one attempt to read real sectors from a drive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectorRead {
    /// The sectors the attempt covered.
    pub sectors: u32,
    /// The bytes the attempt returned.
    pub bytes: u64,
    /// The wall time the attempt took, in microseconds.
    pub elapsed_micros: u64,
}

/// What one measured drive produced.
#[derive(Clone, Debug)]
pub struct DriveScan {
    /// The drive that was measured.
    pub device: DriveDevice,
    /// The telemetry the measurement produced.
    pub health: DriveHealth,
    /// The sectors the measurement read.
    pub sectors: u64,
    /// The bytes the measurement read.
    pub bytes: u64,
    /// The attempts the measurement spent.
    pub attempts: u64,
    /// The fault that stopped the measurement, when one did.
    pub fault: Option<String>,
}

impl DriveScan {
    /// The condition derived from the measurement. A scan that suffered a
    /// fault before any sector could be read is unavailable rather than sound.
    pub fn condition(&self) -> DiscCondition {
        if self.fault.is_some() && self.sectors == 0 {
            DiscCondition::Unavailable
        } else {
            self.health.condition()
        }
    }

    /// A deterministic plain-text rendering of the measurement.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("drive {}\n", self.device.name));
        if !self.device.label.is_empty() {
            out.push_str(&format!("  label {}\n", self.device.label));
        }
        if !self.device.kind.is_empty() {
            out.push_str(&format!("  kind {}\n", self.device.kind));
        }
        match &self.fault {
            Some(fault) => out.push_str(&format!("  fault {fault}\n")),
            None => out.push_str("  fault none\n"),
        }
        out.push_str(&format!(
            "  read {} sectors  {} bytes  {} attempts\n",
            self.sectors, self.bytes, self.attempts
        ));
        out.push_str(&self.health.render_report_with_condition(self.condition()));
        out
    }
}

/// Measures one optical drive by reading its real sectors.
///
/// The drive is opened through the platform's own optical device, so the
/// measurement exercises the drive, its firmware and the medium in it.
/// Every read is given the attempt budget the caller chose: a read that
/// fails and then succeeds is a retried read, and a read that fails on
/// every attempt is a failed read. No outcome is invented, and a drive
/// that cannot be read reports the fault the platform raised rather than a
/// figure standing in for one.
pub fn scan_drive(device: &DriveDevice, attempts: u64) -> R<DriveScan> {
    let io = match disc_os_ffi::dvd_css_io::DvdDriveIo::open(&device.root) {
        Ok(io) => io,
        Err(fault) => {
            return Ok(DriveScan {
                device: device.clone(),
                health: DriveHealth::new(),
                sectors: 0,
                bytes: 0,
                attempts: 0,
                fault: Some(format!(
                    "the drive {} could not be opened: {fault}",
                    device.root.display()
                )),
            });
        }
    };
    scan_drive_io(device, &io, attempts)
}

/// Measures one already-opened drive or image descriptor by reading its real sectors.
pub fn scan_drive_io(
    device: &DriveDevice,
    io: &disc_os_ffi::dvd_css_io::DvdDriveIo,
    attempts: u64,
) -> R<DriveScan> {
    let budget = attempts.max(1);
    let mut health = DriveHealth::new();
    let mut scan = DriveScan {
        device: device.clone(),
        health: DriveHealth::new(),
        sectors: 0,
        bytes: 0,
        attempts: 0,
        fault: None,
    };
    let capacity = match io.capacity() {
        Ok(bytes) => bytes,
        Err(fault) => {
            scan.fault = Some(format!(
                "the drive {} holds no readable medium: {fault}",
                device.root.display()
            ));
            return Ok(scan);
        }
    };
    let total_sectors = capacity / SECTOR_BYTES;
    if total_sectors == 0 {
        scan.fault = Some(format!(
            "the drive {} holds no readable medium",
            device.root.display()
        ));
        return Ok(scan);
    }
    let mut sector = 0u64;
    let mut rate_sector = 0u64;
    let mut rate_sectors = 0u32;
    let mut rate_micros = 0u64;
    while sector < total_sectors {
        let count = HEALTH_WINDOW_SECTORS.min((total_sectors - sector) as u32);
        let started = std::time::Instant::now();
        let mut attempt = 0u64;
        let mut read = None;
        while attempt < budget {
            attempt += 1;
            let mut buffer = vec![0u8; count as usize * SECTOR_BYTES as usize];
            match io.read_raw_sectors(sector, &mut buffer) {
                Ok(got) if got >= SECTOR_BYTES as usize => {
                    let elapsed = started.elapsed().as_micros().max(1) as u64;
                    read = Some(SectorRead {
                        sectors: count,
                        bytes: (got / SECTOR_BYTES as usize * SECTOR_BYTES as usize) as u64,
                        elapsed_micros: elapsed,
                    });
                    break;
                }
                Ok(_) => {
                    // A short read is an unreadable range: the drive gave
                    // back less than the sectors asked for.
                    if attempt == budget {
                        read = Some(SectorRead {
                            sectors: count,
                            bytes: 0,
                            elapsed_micros: started.elapsed().as_micros().max(1) as u64,
                        });
                    }
                }
                Err(_) => {
                    if attempt == budget {
                        read = Some(SectorRead {
                            sectors: count,
                            bytes: 0,
                            elapsed_micros: started.elapsed().as_micros().max(1) as u64,
                        });
                    }
                }
            }
        }
        let Some(read) = read else {
            scan.fault = Some(format!(
                "the drive {} stopped answering at sector {sector}",
                device.root.display()
            ));
            break;
        };
        let outcome = if read.bytes == 0 {
            ReadOutcome::Failed
        } else if attempt > 1 {
            ReadOutcome::Retried
        } else {
            ReadOutcome::FirstPass
        };
        health.record_read(ReadObservation {
            sector,
            sectors: count,
            attempts: attempt,
            outcome,
        })?;
        scan.attempts = scan.attempts.saturating_add(attempt);
        scan.sectors += u64::from(count);
        scan.bytes += read.bytes;
        rate_sectors += count;
        rate_micros += read.elapsed_micros;
        if rate_sectors >= RATE_WINDOW_SECTORS {
            health.record_rate_sample(RateSample {
                sector: rate_sector,
                sectors: rate_sectors,
                elapsed_micros: rate_micros,
            })?;
            rate_sector += u64::from(rate_sectors);
            rate_sectors = 0;
            rate_micros = 0;
        }
        sector += u64::from(count);
    }
    if rate_sectors > 0 {
        health.record_rate_sample(RateSample {
            sector: rate_sector,
            sectors: rate_sectors,
            elapsed_micros: rate_micros,
        })?;
    }
    scan.health = health;
    Ok(scan)
}

/// Measures every optical drive the platform reports.
///
/// A machine with no optical drive reports so plainly: the measurement
/// fails with the fact that no drive is attached rather than with a figure
/// that stands in for one.
pub fn scan_attached_drives(attempts: u64) -> R<Vec<DriveScan>> {
    let devices = drive_devices();
    if devices.is_empty() {
        return Err("no optical drive is attached to this machine".into());
    }
    let mut scans = Vec::new();
    for device in &devices {
        scans.push(scan_drive(device, attempts)?);
    }
    Ok(scans)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(sector: u64, sectors: u32, attempts: u64, outcome: ReadOutcome) -> ReadObservation {
        ReadObservation {
            sector,
            sectors,
            attempts,
            outcome,
        }
    }

    fn sample(sector: u64, sectors: u32, elapsed_micros: u64) -> RateSample {
        RateSample {
            sector,
            sectors,
            elapsed_micros,
        }
    }

    fn recorded(reads: &[ReadObservation], samples: &[RateSample]) -> DriveHealth {
        let mut health = DriveHealth::new();
        for read in reads {
            health.record_read(*read).unwrap();
        }
        for rate in samples {
            health.record_rate_sample(*rate).unwrap();
        }
        health
    }

    #[test]
    fn integer_sqrt_matches_the_floor_square_root() {
        assert_eq!(integer_sqrt(0), 0);
        assert_eq!(integer_sqrt(1), 1);
        assert_eq!(integer_sqrt(3), 1);
        assert_eq!(integer_sqrt(4), 2);
        assert_eq!(integer_sqrt(15), 3);
        assert_eq!(integer_sqrt(16), 4);
        assert_eq!(integer_sqrt(1u128 << 126), 1u128 << 63);
        assert_eq!(integer_sqrt(10u128.pow(30)), 10u128.pow(15));
        assert_eq!(integer_sqrt(u128::MAX), 18446744073709551615);
        let mut value: u128 = 0x9E3779B97F4A7C15;
        for _ in 0..64 {
            let root = integer_sqrt(value);
            assert!(root * root <= value);
            let upper = (root + 1).checked_mul(root + 1);
            assert!(upper.is_none_or(|squared| squared > value));
            value = value
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                >> 17;
        }
    }

    #[test]
    fn record_read_rejects_inconsistent_observations() {
        let mut health = DriveHealth::new();
        assert!(health
            .record_read(obs(0, 0, 1, ReadOutcome::FirstPass))
            .is_err());
        assert!(health
            .record_read(obs(0, 1, 0, ReadOutcome::FirstPass))
            .is_err());
        assert!(health
            .record_read(obs(0, 1, 2, ReadOutcome::FirstPass))
            .is_err());
        assert!(health
            .record_read(obs(0, 1, 1, ReadOutcome::Retried))
            .is_err());
        assert!(health
            .record_read(obs(u64::MAX - 1, 3, 1, ReadOutcome::FirstPass))
            .is_err());
        // The last addressable sector is valid.
        assert!(health
            .record_read(obs(u64::MAX, 1, 1, ReadOutcome::FirstPass))
            .is_ok());
        // A failed read records the attempts it spent.
        assert!(health
            .record_read(obs(1, 4, 3, ReadOutcome::Failed))
            .is_ok());
    }

    #[test]
    fn record_rate_sample_rejects_empty_windows() {
        let mut health = DriveHealth::new();
        assert!(health.record_rate_sample(sample(0, 0, 100)).is_err());
        assert!(health.record_rate_sample(sample(0, 64, 0)).is_err());
        assert!(health.record_rate_sample(sample(0, 64, 100)).is_ok());
    }

    #[test]
    fn retry_statistics_counts_attempts_and_histograms() {
        let reads = vec![
            obs(100, 4, 1, ReadOutcome::FirstPass),
            obs(104, 4, 2, ReadOutcome::Retried),
            obs(108, 4, 5, ReadOutcome::Retried),
            obs(112, 2, 3, ReadOutcome::Failed),
            obs(114, 2, 1, ReadOutcome::Failed),
        ];
        let stats = recorded(&reads, &[]).retry_statistics();
        assert_eq!(stats.reads, 5);
        assert_eq!(stats.sectors_read, 12);
        assert_eq!(stats.sectors_failed, 4);
        assert_eq!(stats.sectors_retried, 8);
        assert_eq!(stats.first_pass_reads, 1);
        assert_eq!(stats.retried_reads, 2);
        assert_eq!(stats.failed_reads, 2);
        assert_eq!(stats.retries, 7);
        assert_eq!(stats.max_attempts, 5);
        assert_eq!(stats.worst_sector, Some(108));
        assert_eq!(stats.attempts, vec![(1, 2), (2, 1), (3, 1), (5, 1)]);
        assert_eq!(stats.retry_permille, 400);
        assert_eq!(stats.failure_permille, 400);
    }

    #[test]
    fn retry_statistics_of_an_empty_session_is_zero() {
        let stats = DriveHealth::new().retry_statistics();
        assert_eq!(stats, RetryStatistics::default());
        assert_eq!(stats.worst_sector, None);
        assert!(stats.attempts.is_empty());
    }

    #[test]
    fn rate_profile_matches_hand_computed_values() {
        let samples = vec![
            sample(0, 64, 100_000),   // 640000 milli-sectors per second
            sample(64, 64, 200_000),  // 320000
            sample(128, 64, 128_000), // 500000
        ];
        let profile = recorded(&[], &samples).rate_profile();
        assert_eq!(profile.samples, 3);
        assert_eq!(profile.total_sectors, 192);
        assert_eq!(profile.total_micros, 428_000);
        assert_eq!(profile.mean_rate_milli, 486_666);
        assert_eq!(profile.throughput_milli, 448_598);
        assert_eq!(profile.min_rate_milli, 320_000);
        assert_eq!(profile.max_rate_milli, 640_000);
        assert_eq!(profile.jitter_milli, 130_979);
        assert_eq!(profile.jitter_permille, 269);
        assert_eq!(profile.slowdown_permille, 359);
        assert_eq!(profile.slowest, Some(sample(64, 64, 200_000)));
    }

    #[test]
    fn rate_profile_of_an_empty_session_is_zero() {
        let profile = DriveHealth::new().rate_profile();
        assert_eq!(profile, RateProfile::default());
        assert_eq!(profile.slowest, None);
    }

    #[test]
    fn rate_profile_picks_the_earliest_sector_on_a_rate_tie() {
        let samples = vec![sample(50, 64, 100_000), sample(10, 64, 100_000)];
        let profile = recorded(&[], &samples).rate_profile();
        assert_eq!(profile.min_rate_milli, 640_000);
        assert_eq!(profile.slowest, Some(sample(10, 64, 100_000)));
    }

    #[test]
    fn slowdown_detects_a_second_half_regression() {
        let regressing = vec![
            sample(0, 64, 100_000),
            sample(1, 64, 100_000),
            sample(2, 64, 200_000),
            sample(3, 64, 200_000),
        ];
        assert_eq!(
            recorded(&[], &regressing).rate_profile().slowdown_permille,
            500
        );
        let recovering = vec![
            sample(0, 64, 200_000),
            sample(1, 64, 200_000),
            sample(2, 64, 100_000),
            sample(3, 64, 100_000),
        ];
        assert_eq!(
            recorded(&[], &recovering).rate_profile().slowdown_permille,
            0
        );
    }

    #[test]
    fn heatmap_attributes_every_sector_to_its_own_bin() {
        let reads = vec![
            obs(1_000, 32, 3, ReadOutcome::Failed),
            obs(2_000, 64, 3, ReadOutcome::Retried),
            obs(3_000, 32, 1, ReadOutcome::FirstPass),
        ];
        let health = recorded(&reads, &[]);
        let map = health.region_heatmap();
        assert_eq!(map.base_sector, 1_000);
        assert_eq!(map.span, 2_032);
        assert_eq!(map.bins.len(), HEATMAP_BINS);
        let bin = |index: usize| map.bins.iter().find(|b| b.index == index).unwrap();
        assert_eq!((bin(0).start_sector, bin(0).end_sector), (1_000, 1_063));
        assert_eq!((bin(15).start_sector, bin(15).end_sector), (1_953, 2_015));
        assert_eq!((bin(16).start_sector, bin(16).end_sector), (2_016, 2_079));
        assert_eq!((bin(31).start_sector, bin(31).end_sector), (2_969, 3_031));
        assert_eq!(
            (bin(0).sectors, bin(0).failed_sectors, bin(0).retried_sectors),
            (32, 32, 0)
        );
        assert_eq!((bin(15).sectors, bin(15).retried_sectors), (16, 16));
        assert_eq!((bin(16).sectors, bin(16).retried_sectors), (48, 48));
        assert_eq!((bin(31).sectors, bin(31).failed_sectors), (32, 0));
        assert_eq!(bin(0).severity, BinSeverity::Light);
        let busy = [0usize, 15, 16, 31];
        assert!(map
            .bins
            .iter()
            .filter(|b| !busy.contains(&b.index))
            .all(|b| b.sectors == 0 && b.severity == BinSeverity::Clear));
        assert_eq!(
            map.bins.iter().map(|b| b.retried_sectors).sum::<u64>(),
            health.retry_statistics().sectors_retried
        );
    }

    #[test]
    fn heatmap_bin_edges_land_in_the_first_and_last_bin() {
        let reads = vec![
            obs(0, 1, 3, ReadOutcome::Failed),
            obs(1_000, 1, 3, ReadOutcome::Failed),
        ];
        let map = recorded(&reads, &[]).region_heatmap();
        assert_eq!(map.base_sector, 0);
        assert_eq!(map.span, 1_001);
        assert_eq!(map.bins[0].failed_sectors, 1);
        assert_eq!(map.bins[31].failed_sectors, 1);
        assert!(map.bins[1..31].iter().all(|b| b.failed_sectors == 0));
    }

    #[test]
    fn heatmap_severity_follows_the_failed_sector_thresholds() {
        assert_eq!(bin_severity(0), BinSeverity::Clear);
        assert_eq!(bin_severity(1), BinSeverity::Trace);
        assert_eq!(bin_severity(4), BinSeverity::Trace);
        assert_eq!(bin_severity(5), BinSeverity::Light);
        assert_eq!(bin_severity(32), BinSeverity::Light);
        assert_eq!(bin_severity(33), BinSeverity::Heavy);
        assert_eq!(bin_severity(128), BinSeverity::Heavy);
        assert_eq!(bin_severity(129), BinSeverity::Severe);
    }

    #[test]
    fn heatmap_of_an_empty_session_has_thirty_two_clear_bins() {
        let map = DriveHealth::new().region_heatmap();
        assert_eq!(map.base_sector, 0);
        assert_eq!(map.span, 0);
        assert_eq!(map.bins.len(), HEATMAP_BINS);
        assert!(map.bins.iter().all(|b| b.sectors == 0
            && b.failed_sectors == 0
            && b.retried_sectors == 0
            && b.severity == BinSeverity::Clear));
    }

    #[test]
    fn heatmap_render_lists_every_bin_and_the_severity_strip() {
        let reads = vec![
            obs(1_000, 32, 3, ReadOutcome::Failed),
            obs(2_000, 64, 3, ReadOutcome::Retried),
            obs(3_000, 32, 1, ReadOutcome::FirstPass),
        ];
        let rendered = recorded(&reads, &[]).region_heatmap().render();
        let bin_lines: Vec<&str> = rendered
            .lines()
            .filter(|line| {
                line.get(..2)
                    .is_some_and(|head| head.chars().all(|c| c.is_ascii_digit()))
            })
            .collect();
        assert_eq!(bin_lines.len(), HEATMAP_BINS);
        let strip = rendered
            .lines()
            .find(|line| line.starts_with("severity strip"))
            .expect("severity strip");
        let chars: Vec<char> = strip["severity strip: ".len()..].chars().collect();
        assert_eq!(chars.len(), HEATMAP_BINS);
        // The 32-failed-sector bin is Light; every other bin is Clear.
        assert_eq!(chars[0], '-');
        assert!(chars[1..].iter().all(|c| *c == '.'));
    }

    #[test]
    fn splice_gaps_merge_adjacent_and_overlapping_runs() {
        let reads = vec![
            obs(100, 4, 3, ReadOutcome::Failed),
            obs(104, 4, 3, ReadOutcome::Failed),
            obs(108, 8, 3, ReadOutcome::Failed),
            obs(500, 2, 3, ReadOutcome::Failed),
            obs(503, 3, 3, ReadOutcome::Failed),
            obs(1_000, 10, 3, ReadOutcome::Failed),
            obs(1_005, 10, 3, ReadOutcome::Failed),
        ];
        let audit = recorded(&reads, &[]).splice_gap_audit();
        assert_eq!(
            audit.gaps,
            vec![
                SpliceGap {
                    start: 100,
                    end: 115,
                    length: 16,
                    severity: GapSeverity::Medium
                },
                SpliceGap {
                    start: 500,
                    end: 501,
                    length: 2,
                    severity: GapSeverity::Small
                },
                SpliceGap {
                    start: 503,
                    end: 505,
                    length: 3,
                    severity: GapSeverity::Small
                },
                SpliceGap {
                    start: 1_000,
                    end: 1_014,
                    length: 15,
                    severity: GapSeverity::Medium
                },
            ]
        );
        assert_eq!(audit.total_failed_sectors, 36);
        assert_eq!(
            audit.longest,
            Some(SpliceGap {
                start: 100,
                end: 115,
                length: 16,
                severity: GapSeverity::Medium
            })
        );
    }

    #[test]
    fn splice_gap_severity_uses_the_length_thresholds() {
        assert_eq!(gap_severity(1), GapSeverity::Small);
        assert_eq!(gap_severity(8), GapSeverity::Small);
        assert_eq!(gap_severity(9), GapSeverity::Medium);
        assert_eq!(gap_severity(64), GapSeverity::Medium);
        assert_eq!(gap_severity(65), GapSeverity::Large);
        assert_eq!(gap_severity(512), GapSeverity::Large);
        assert_eq!(gap_severity(513), GapSeverity::Critical);
    }

    #[test]
    fn splice_gaps_pick_the_earliest_run_on_a_length_tie() {
        let reads = vec![
            obs(20, 5, 3, ReadOutcome::Failed),
            obs(10, 5, 3, ReadOutcome::Failed),
        ];
        let audit = recorded(&reads, &[]).splice_gap_audit();
        assert_eq!(audit.gaps.len(), 2);
        assert_eq!(audit.longest.map(|gap| gap.start), Some(10));
    }

    #[test]
    fn condition_ladder_spans_sound_to_failing() {
        // Sound: healthy reads and uniform rates.
        let mut reads = Vec::new();
        let mut samples = Vec::new();
        for sector in 0..100 {
            reads.push(obs(sector, 4, 1, ReadOutcome::FirstPass));
            if sector < 10 {
                samples.push(sample(sector * 64, 64, 100_000));
            }
        }
        let healthy = recorded(&reads, &samples);
        assert_eq!(healthy.condition(), DiscCondition::Sound);
        assert!(healthy.care_advice().is_empty());

        // Watch: a retry rate of exactly 25 per mille.
        let mut reads = Vec::new();
        for sector in 0..975 {
            reads.push(obs(sector, 1, 1, ReadOutcome::FirstPass));
        }
        for sector in 1_000..1_025 {
            reads.push(obs(sector, 1, 2, ReadOutcome::Retried));
        }
        assert_eq!(
            recorded(&reads, &[]).condition(),
            DiscCondition::Watch
        );

        // Degraded: a retry rate of 100 per mille.
        let mut reads = Vec::new();
        for sector in 0..900 {
            reads.push(obs(sector, 1, 1, ReadOutcome::FirstPass));
        }
        for sector in 1_000..1_100 {
            reads.push(obs(sector, 1, 2, ReadOutcome::Retried));
        }
        assert_eq!(
            recorded(&reads, &[]).condition(),
            DiscCondition::Degraded
        );

        // Failing: a failure rate of 100 per mille.
        let mut reads = Vec::new();
        for sector in 0..9 {
            reads.push(obs(sector, 1, 1, ReadOutcome::FirstPass));
        }
        reads.push(obs(1_000, 1, 3, ReadOutcome::Failed));
        assert_eq!(
            recorded(&reads, &[]).condition(),
            DiscCondition::Failing
        );
    }

    #[test]
    fn condition_fails_on_a_critical_gap_below_the_failure_rate() {
        let mut reads = Vec::new();
        for sector in 0..10 {
            reads.push(obs(sector, 1, 1, ReadOutcome::FirstPass));
        }
        reads.push(obs(1_000, 513, 4, ReadOutcome::Failed));
        let health = recorded(&reads, &[]);
        assert_eq!(health.retry_statistics().failure_permille, 90);
        assert_eq!(health.condition(), DiscCondition::Failing);
    }

    #[test]
    fn care_advice_is_empty_for_a_healthy_disc() {
        let mut reads = Vec::new();
        let mut samples = Vec::new();
        for sector in 0..50 {
            reads.push(obs(sector, 4, 1, ReadOutcome::FirstPass));
            if sector < 10 {
                samples.push(sample(sector * 64, 64, 100_000));
            }
        }
        let health = recorded(&reads, &samples);
        assert!(health.care_advice().is_empty());
        assert_eq!(health.condition(), DiscCondition::Sound);
    }

    #[test]
    fn care_advice_recommends_cleaning_for_localized_retries() {
        let reads = vec![
            obs(0, 1, 1, ReadOutcome::FirstPass),
            obs(100_000, 1, 1, ReadOutcome::FirstPass),
            obs(1_000, 32, 2, ReadOutcome::Retried),
        ];
        let advice = recorded(&reads, &[]).care_advice();
        let clean = advice
            .iter()
            .find(|action| action.summary == "Clean the disc surface")
            .expect("localized retries recommend cleaning");
        assert_eq!(clean.priority, 2);
        assert_eq!(clean.area, CareArea::Disc);
        assert!(clean.detail.contains("bin 0"));
    }

    #[test]
    fn care_advice_spread_retries_do_not_recommend_cleaning() {
        let reads = vec![
            obs(0, 1, 1, ReadOutcome::FirstPass),
            obs(100_000, 1, 1, ReadOutcome::FirstPass),
            obs(1_000, 32, 2, ReadOutcome::Retried),
            obs(50_000, 32, 2, ReadOutcome::Retried),
        ];
        let advice = recorded(&reads, &[]).care_advice();
        assert!(advice
            .iter()
            .all(|action| action.summary != "Clean the disc surface"));
        assert!(advice
            .iter()
            .any(|action| action.summary == "Compare against a known-good disc"));
    }

    #[test]
    fn care_advice_recommends_a_slower_speed_for_unstable_rates() {
        let samples = vec![
            sample(0, 64, 100_000),
            sample(1, 64, 64_000_000),
            sample(2, 64, 100_000),
            sample(3, 64, 64_000_000),
        ];
        let health = recorded(&[], &samples);
        assert!(health.rate_profile().jitter_permille >= 300);
        let advice = health.care_advice();
        assert_eq!(advice.len(), 1);
        assert_eq!(advice[0].priority, 3);
        assert_eq!(advice[0].area, CareArea::ReadPolicy);
        assert_eq!(advice[0].summary, "Slow the read speed");
    }

    #[test]
    fn care_advice_recommends_a_wider_retry_window() {
        let reads = vec![
            obs(0, 1, 1, ReadOutcome::FirstPass),
            obs(1, 1, 9, ReadOutcome::Retried),
        ];
        let advice = recorded(&reads, &[]).care_advice();
        let window = advice
            .iter()
            .find(|action| action.summary == "Widen the retry window")
            .expect("a nine-attempt read widens the retry window");
        assert_eq!(window.priority, 4);
        assert_eq!(window.area, CareArea::ReadPolicy);
    }

    #[test]
    fn care_advice_flags_physical_damage_for_a_critical_gap() {
        let mut reads = Vec::new();
        for sector in 0..10 {
            reads.push(obs(sector, 1, 1, ReadOutcome::FirstPass));
        }
        reads.push(obs(1_000, 513, 4, ReadOutcome::Failed));
        let advice = recorded(&reads, &[]).care_advice();
        let damage = advice
            .iter()
            .find(|action| action.priority == 1)
            .expect("a critical gap is the most urgent action");
        assert_eq!(damage.area, CareArea::Disc);
        assert_eq!(damage.summary, "Inspect the disc for physical damage");
        assert!(damage.detail.contains("513 consecutive sectors"));
    }

    #[test]
    fn care_advice_priorities_are_ordered_and_stable() {
        let mut reads = vec![
            obs(0, 1, 1, ReadOutcome::FirstPass),
            obs(19, 1, 1, ReadOutcome::FirstPass),
        ];
        for sector in 2..20 {
            reads.push(obs(sector * 1_000, 1, 1, ReadOutcome::FirstPass));
        }
        reads.push(obs(500_000, 32, 9, ReadOutcome::Retried));
        reads.push(obs(600_000, 513, 4, ReadOutcome::Failed));
        let samples = vec![
            sample(0, 64, 100_000),
            sample(1, 64, 64_000_000),
            sample(2, 64, 100_000),
            sample(3, 64, 64_000_000),
        ];
        let health = recorded(&reads, &samples);
        let advice = health.care_advice();
        let summaries: Vec<&str> = advice.iter().map(|a| a.summary.as_str()).collect();
        assert_eq!(
            summaries,
            vec![
                "Inspect the disc for physical damage",
                "Clean the disc surface",
                "Slow the read speed",
                "Widen the retry window",
            ]
        );
        let priorities: Vec<u8> = advice.iter().map(|a| a.priority).collect();
        assert!(priorities.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(advice, health.care_advice());
    }

    #[test]
    fn every_analysis_is_record_order_independent() {
        let reads = [
            obs(1_000, 8, 1, ReadOutcome::FirstPass),
            obs(1_100, 4, 3, ReadOutcome::Retried),
            obs(1_200, 16, 4, ReadOutcome::Failed),
            obs(5_000, 4, 2, ReadOutcome::Retried),
            obs(5_100, 8, 1, ReadOutcome::FirstPass),
        ];
        let samples = [
            sample(0, 64, 100_000),
            sample(64, 64, 150_000),
            sample(128, 64, 90_000),
            sample(200, 64, 300_000),
        ];
        let mut forward = DriveHealth::new();
        let mut reversed = DriveHealth::new();
        for read in &reads {
            forward.record_read(*read).unwrap();
        }
        for rate in &samples {
            forward.record_rate_sample(*rate).unwrap();
        }
        for read in reads.iter().rev() {
            reversed.record_read(*read).unwrap();
        }
        for rate in samples.iter().rev() {
            reversed.record_rate_sample(*rate).unwrap();
        }
        assert_eq!(forward.retry_statistics(), reversed.retry_statistics());
        assert_eq!(forward.rate_profile(), reversed.rate_profile());
        assert_eq!(forward.region_heatmap(), reversed.region_heatmap());
        assert_eq!(forward.splice_gap_audit(), reversed.splice_gap_audit());
        assert_eq!(forward.condition(), reversed.condition());
        assert_eq!(forward.care_advice(), reversed.care_advice());
        assert_eq!(forward.render_report(), reversed.render_report());
    }

    #[test]
    fn report_renders_every_section() {
        let report = DriveHealth::new().render_report();
        assert!(report.contains("drive health report"));
        assert!(report.contains("condition: unmeasured"));
        assert!(!report.contains("condition: sound"));
        assert!(report.contains("sector retry statistics"));
        assert!(report.contains("read rate profile"));
        assert!(report.contains("region heatmap"));
        assert!(report.contains("no splice gaps"));
        assert!(report.contains("no care actions indicated"));

        let reads = vec![
            obs(1_000, 32, 1, ReadOutcome::FirstPass),
            obs(2_000, 64, 3, ReadOutcome::Retried),
            obs(3_000, 32, 1, ReadOutcome::FirstPass),
            obs(4_000, 16, 2, ReadOutcome::Failed),
        ];
        let samples = vec![sample(0, 64, 100_000), sample(64, 64, 200_000)];
        let report = recorded(&reads, &samples).render_report();
        assert!(report.contains("condition: failing"));
        assert!(report.contains("attempts histogram"));
        assert!(report.contains("worst sector 2000"));
        assert!(report.contains("slowest window: sector 64"));
        assert!(report.contains("longest 16 sectors at 4000..4015"));
        assert!(report.contains("care advice"));
    }

    #[test]
    fn the_module_starts_no_external_program_and_holds_no_unsafe() {
        // The module is one file, so the scan list is the file itself.
        // The test module is cut off first: it names the very needles it
        // looks for, and those names are test text, not product code.
        let source = include_str!("drive_health.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for needle in [
            "Command",
            "process::Command",
            "unsafe {",
            "unsafe fn",
            "unsafe impl",
            "unsafe extern",
        ] {
            assert!(!product.contains(needle), "{needle} must not appear");
        }
    }

    #[test]
    fn product_text_carries_no_hype_naming_tokens() {
        let source = include_str!("drive_health.rs");
        let product = source.split("#[cfg(test)]").next().unwrap().to_lowercase();
        for token in [
            "native",
            "sota",
            "frontier",
            "elite",
            "ultimate",
            "advanced",
            "enhanced",
            "next-gen",
            "smart",
            "premium",
            "turbo",
            "robust",
            "seamless",
        ] {
            assert!(!product.contains(token), "the naming token {token:?} must not appear");
        }
    }

    #[test]
    fn empty_session_and_faulted_scan_never_report_sound() {
        let empty = DriveHealth::new();
        assert_eq!(empty.condition(), DiscCondition::Unmeasured);
        assert_eq!(condition_name(empty.condition()), "unmeasured");

        let faulted = DriveScan {
            device: DriveDevice {
                name: "/dev/sr0".into(),
                root: std::path::PathBuf::from("/dev/sr0"),
                label: String::new(),
                kind: String::new(),
            },
            health: DriveHealth::new(),
            sectors: 0,
            bytes: 0,
            attempts: 0,
            fault: Some("the drive /dev/sr0 holds no readable medium".into()),
        };
        assert_eq!(faulted.condition(), DiscCondition::Unavailable);
        let rendered = faulted.render();
        assert!(rendered.contains("condition: unavailable"), "{rendered}");
        assert!(!rendered.contains("condition: sound"), "{rendered}");
        assert!(rendered.contains("holds no readable medium"), "{rendered}");
    }

    #[test]
    fn scan_drive_io_reads_real_image_sectors_with_wide_attempt_budget() {
        let dir = std::env::temp_dir().join(format!(
            "drive-health-scan-io-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("disc-image.iso");
        let sectors = 96usize;
        let payload: Vec<u8> = (0..sectors * SECTOR_BYTES as usize)
            .map(|i| ((i * 19 + 5) % 251) as u8)
            .collect();
        std::fs::write(&img, &payload).unwrap();

        let io = disc_os_ffi::dvd_css_io::DvdDriveIo::open_image(&img).unwrap();
        let device = DriveDevice {
            name: img.display().to_string(),
            root: img.clone(),
            label: "TEST_ISO".into(),
            kind: "ISO".into(),
        };
        // Attempts > 255 must work without an artificial u8 ceiling.
        let scan = scan_drive_io(&device, &io, 300).unwrap();
        assert_eq!(scan.fault, None);
        assert_eq!(scan.sectors, sectors as u64);
        assert_eq!(scan.bytes, payload.len() as u64);
        assert_eq!(scan.condition(), DiscCondition::Sound);
        assert_eq!(scan.health.retry_statistics().reads, 3);
        assert_eq!(scan.health.rate_profile().samples, 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_optical_drive_refuses_non_optical_paths() {
        let dir = std::env::temp_dir();
        let err = resolve_optical_drive(&dir).expect_err("temp dir is not an optical drive");
        assert!(err.contains("not an optical drive"), "{err}");

        #[cfg(target_os = "linux")]
        for path in ["/", "/dev/null", "/dev/nvme0n1", "/dev/loop0"] {
            let p = std::path::Path::new(path);
            if p.exists() {
                let err = resolve_optical_drive(p)
                    .expect_err(&format!("{path} must be refused as non-optical"));
                assert!(err.contains("not an optical drive"), "{path}: {err}");
            }
        }
    }

    #[test]
    fn product_names_carry_no_version_labels() {
        let source = include_str!("drive_health.rs");
        let product = source.split("#[cfg(test)]").next().unwrap();
        for word in product.split(|c: char| !c.is_ascii_alphanumeric()) {
            let low = word.to_ascii_lowercase();
            let labeled = low.len() >= 2
                && low.starts_with('v')
                && low[1..].bytes().all(|c| c.is_ascii_digit());
            assert!(!labeled, "the version label {word:?} must not appear");
        }
    }
}