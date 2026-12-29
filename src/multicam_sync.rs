// ---------------------------------------------------------------------------
// A group of cameras that record the same event, and the work that lines
// them up.
// ---------------------------------------------------------------------------
// Six parts, each usable on its own:
//
// 1. *The clock* — the frame rate of a camera and the timecode it counts,
//    including the drop-frame clock that skips numbers so the hour stays
//    honest against the wall clock.
// 2. *The angles* — the cameras of the group, their clocks, their sound and
//    the marks the operator sets by hand. A group holds as many angles as it
//    is given; the module holds no camera count of its own.
// 3. *The sound* — the solver that finds how far one recording sits from
//    another, to the sample and to the fraction of a sample, and the drift it
//    measures when two clocks run at different speeds.
// 4. *The alignment* — what the group does with the clock, the marks and the
//    sound: the offset of every angle from the master.
// 5. *The cut* — the live cut list, the ripple that moves the rest of the
//    recording when a cut is trimmed, and the single-track edit list the
//    recording flattens into.
// 6. *The audio* — how the program sound follows the picture or stays on the
//    master angle, and the fade that joins two angles.
//
// # Numbers
//
// Every bound the module applies is one the caller supplies: the longest lag
// the solver searches, the window and the hop it measures drift with, the
// smallest overlap two signals must share, the smallest correlation it
// accepts as a match, the smallest gap between the best match and the
// runner-up, the fade the audio joins two angles with. The module states no
// bound of its own, holds no camera count, and refuses nothing it can
// measure.
//
// # The shape of an offset
//
// The offset of an angle is the master frame that lines up with the first
// frame of that angle. A positive offset means the angle started later than
// the master. The sound solver works the same way in samples: the offset of
// a recording is the sample of the reference that lines up with the first
// sample of the target, so a positive offset means the target runs behind the
// reference.
//
// # Determinism
//
// The module reads no clock, no file and no environment, starts no program
// and holds no unsafe code. The same inputs give the same answer every time.

use std::fmt;

/// Why the module refuses an operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SyncError {
    /// The settings the caller gave cannot be used.
    Settings(String),
    /// The two recordings cannot be compared.
    Comparison(String),
    /// The group does not hold what the operation needs.
    Group(String),
}

impl fmt::Display for SyncError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Settings(text) => write!(f, "the settings cannot be used: {text}"),
            Self::Comparison(text) => write!(f, "the recordings cannot be compared: {text}"),
            Self::Group(text) => write!(f, "the group cannot do that: {text}"),
        }
    }
}

impl std::error::Error for SyncError {}

// ---------------------------------------------------------------------------
// The rate and the clock
// ---------------------------------------------------------------------------

/// The frame rate of a camera and the clock it counts on.
///
/// The rate holds two numbers: the counting rate of the clock, which is the
/// rate a timecode is written in, and the exact rate the camera runs at,
/// which is the rate the wall clock sees. The two differ for the rates that
/// came from the television clock: a camera that counts 30 frames a second
/// but runs at 30000 frames in 1001 seconds drifts against the wall clock,
/// and the drop-frame clock is the correction for that drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameRate {
    /// The counting rate of the clock.
    nominal: u32,
    /// Whether the clock skips numbers to keep the hour honest.
    drop_frame: bool,
    /// The frames the camera makes in one second.
    num: u32,
    /// The seconds those frames take.
    den: u32,
}

impl FrameRate {
    /// The rate of a camera that counts 24 frames a second and runs at 24000
    /// frames in 1001 seconds.
    pub const FPS_23_976: FrameRate = FrameRate {
        nominal: 24,
        drop_frame: false,
        num: 24_000,
        den: 1_001,
    };
    /// The rate of a camera that counts 24 frames a second.
    pub const FPS_24: FrameRate = FrameRate {
        nominal: 24,
        drop_frame: false,
        num: 24,
        den: 1,
    };
    /// The rate of a camera that counts 25 frames a second.
    pub const FPS_25: FrameRate = FrameRate {
        nominal: 25,
        drop_frame: false,
        num: 25,
        den: 1,
    };
    /// The rate of a camera that counts 30 frames a second and runs at 30000
    /// frames in 1001 seconds, with a clock that skips numbers.
    pub const FPS_29_97_DROP: FrameRate = FrameRate {
        nominal: 30,
        drop_frame: true,
        num: 30_000,
        den: 1_001,
    };
    /// The rate of a camera that counts 30 frames a second and runs at 30000
    /// frames in 1001 seconds, with a clock that counts every number.
    pub const FPS_29_97: FrameRate = FrameRate {
        nominal: 30,
        drop_frame: false,
        num: 30_000,
        den: 1_001,
    };
    /// The rate of a camera that counts 30 frames a second.
    pub const FPS_30: FrameRate = FrameRate {
        nominal: 30,
        drop_frame: false,
        num: 30,
        den: 1,
    };
    /// The rate of a camera that counts 50 frames a second.
    pub const FPS_50: FrameRate = FrameRate {
        nominal: 50,
        drop_frame: false,
        num: 50,
        den: 1,
    };
    /// The rate of a camera that counts 60 frames a second and runs at 60000
    /// frames in 1001 seconds, with a clock that skips numbers.
    pub const FPS_59_94_DROP: FrameRate = FrameRate {
        nominal: 60,
        drop_frame: true,
        num: 60_000,
        den: 1_001,
    };
    /// The rate of a camera that counts 60 frames a second and runs at 60000
    /// frames in 1001 seconds, with a clock that counts every number.
    pub const FPS_59_94: FrameRate = FrameRate {
        nominal: 60,
        drop_frame: false,
        num: 60_000,
        den: 1_001,
    };
    /// The rate of a camera that counts 60 frames a second.
    pub const FPS_60: FrameRate = FrameRate {
        nominal: 60,
        drop_frame: false,
        num: 60,
        den: 1,
    };

    /// Every rate the module knows.
    pub const ALL: [FrameRate; 10] = [
        Self::FPS_23_976,
        Self::FPS_24,
        Self::FPS_25,
        Self::FPS_29_97,
        Self::FPS_29_97_DROP,
        Self::FPS_30,
        Self::FPS_50,
        Self::FPS_59_94,
        Self::FPS_59_94_DROP,
        Self::FPS_60,
    ];

    /// The counting rate of the clock.
    pub fn nominal_fps(self) -> u32 {
        self.nominal
    }

    /// Whether the clock skips numbers to keep the hour honest.
    pub fn is_drop_frame(self) -> bool {
        self.drop_frame
    }

    /// The frames the camera makes in one second.
    pub fn exact_fps(self) -> f64 {
        f64::from(self.num) / f64::from(self.den)
    }

    /// The name the rate is shown under.
    pub fn label(self) -> &'static str {
        match (self.num, self.den, self.drop_frame) {
            (24_000, 1_001, _) => "23.976",
            (24, 1, _) => "24",
            (25, 1, _) => "25",
            (30_000, 1_001, true) => "29.97 drop",
            (30_000, 1_001, false) => "29.97",
            (30, 1, _) => "30",
            (50, 1, _) => "50",
            (60_000, 1_001, true) => "59.94 drop",
            (60_000, 1_001, false) => "59.94",
            (60, 1, _) => "60",
            _ => "unknown",
        }
    }

    /// The number of frame numbers the clock skips at the start of a minute.
    ///
    /// A clock that skips numbers skips two at 30 frames a second and four
    /// at 60 frames a second, and it skips them in every minute but every
    /// tenth one.
    pub fn drop_count(self) -> u32 {
        if self.drop_frame {
            self.nominal / 15
        } else {
            0
        }
    }

    /// The frames a minute holds when the clock skips nothing.
    pub fn nominal_frames_per_minute(self) -> u64 {
        u64::from(self.nominal) * 60
    }

    /// The frames the clock counts in ten minutes.
    ///
    /// A clock that skips numbers counts fewer frames than ten plain
    /// minutes hold, because six of the minutes in the ten keep every number
    /// and the other nine skip their first numbers.
    pub fn frames_per_ten_minutes(self) -> u64 {
        u64::from(self.nominal) * 600 - u64::from(self.drop_count()) * 9
    }

    /// The frames the clock counts in one day.
    pub fn frames_per_day(self) -> u64 {
        if self.drop_frame {
            u64::from(self.nominal) * 86_400 - u64::from(self.drop_count()) * 1_296
        } else {
            u64::from(self.nominal) * 86_400
        }
    }
}

/// A clock reading on a camera.
///
/// The reading holds the rate it was taken on, so the same four numbers can
/// be read on a plain clock and on a clock that skips numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Timecode {
    hours: u32,
    minutes: u32,
    seconds: u32,
    frames: u32,
    rate: FrameRate,
}

impl Timecode {
    /// A reading of the clock.
    ///
    /// The reading is refused when it counts an hour, a minute, a second or
    /// a frame the clock does not reach, and when it names a frame number a
    /// clock that skips numbers has skipped.
    pub fn new(
        rate: FrameRate,
        hours: u32,
        minutes: u32,
        seconds: u32,
        frames: u32,
    ) -> Result<Timecode, SyncError> {
        if hours >= 24 {
            return Err(SyncError::Settings(format!(
                "the clock stops at the hour 23, not {hours}"
            )));
        }
        if minutes >= 60 {
            return Err(SyncError::Settings(format!(
                "the clock stops at the minute 59, not {minutes}"
            )));
        }
        if seconds >= 60 {
            return Err(SyncError::Settings(format!(
                "the clock stops at the second 59, not {seconds}"
            )));
        }
        if frames >= rate.nominal_fps() {
            return Err(SyncError::Settings(format!(
                "the clock stops at the frame {}, not {frames}",
                rate.nominal_fps() - 1
            )));
        }
        let skip = rate.drop_count();
        if skip > 0 && minutes % 10 != 0 && seconds == 0 && frames < skip {
            return Err(SyncError::Settings(format!(
                "the clock skips the first {skip} frames of every minute but every tenth one"
            )));
        }
        Ok(Timecode {
            hours,
            minutes,
            seconds,
            frames,
            rate,
        })
    }

    /// Reads a clock reading written as `HH:MM:SS:FF` or `HH:MM:SS;FF`.
    pub fn parse(text: &str, rate: FrameRate) -> Result<Timecode, SyncError> {
        let text = text.trim();
        let parts: Vec<&str> = text.split(':').collect();
        let (hours, minutes, seconds, frames) = match parts.len() {
            4 => (parts[0], parts[1], parts[2], parts[3]),
            3 => match parts[2].split_once(';') {
                Some((seconds, frames)) => (parts[0], parts[1], seconds, frames),
                None => {
                    return Err(SyncError::Settings(format!(
                        "the reading {text:?} does not hold four parts"
                    )))
                }
            },
            _ => {
                return Err(SyncError::Settings(format!(
                    "the reading {text:?} does not hold four parts"
                )))
            }
        };
        Timecode::new(
            rate,
            field(hours, "hour", text)?,
            field(minutes, "minute", text)?,
            field(seconds, "second", text)?,
            field(frames, "frame", text)?,
        )
    }

    /// The rate the reading was taken on.
    pub fn rate(self) -> FrameRate {
        self.rate
    }

    /// The hour of the reading.
    pub fn hours(self) -> u32 {
        self.hours
    }

    /// The minute of the reading.
    pub fn minutes(self) -> u32 {
        self.minutes
    }

    /// The second of the reading.
    pub fn seconds(self) -> u32 {
        self.seconds
    }

    /// The frame of the reading.
    pub fn frames(self) -> u32 {
        self.frames
    }

    /// The reading as it is shown on a camera.
    ///
    /// A clock that skips numbers separates the frames with a semicolon, the
    /// way the standard writes them.
    pub fn text(self) -> String {
        let separator = if self.rate.is_drop_frame() { ';' } else { ':' };
        format!(
            "{:02}:{:02}:{:02}{}{:02}",
            self.hours, self.minutes, self.seconds, separator, self.frames
        )
    }

    /// The frames the clock has shown since midnight.
    ///
    /// The count is the number of frame numbers the clock has shown, so a
    /// clock that skips numbers counts fewer frames than the wall clock has
    /// passed.
    pub fn frames_since_midnight(self) -> u64 {
        let nominal =
            (u64::from(self.hours) * 3600 + u64::from(self.minutes) * 60 + u64::from(self.seconds))
                * u64::from(self.rate.nominal_fps())
                + u64::from(self.frames);
        if !self.rate.is_drop_frame() {
            return nominal;
        }
        let minutes = u64::from(self.hours) * 60 + u64::from(self.minutes);
        let skipped = u64::from(self.rate.drop_count()) * (minutes - minutes / 10);
        nominal - skipped
    }

    /// The reading the clock holds after it has shown the given frames.
    pub fn from_frames(rate: FrameRate, frames: u64) -> Timecode {
        let frames = frames % rate.frames_per_day();
        let nominal = if rate.is_drop_frame() {
            drop_frame_nominal(rate, frames)
        } else {
            frames
        };
        let per_minute = rate.nominal_frames_per_minute();
        Timecode {
            hours: (nominal / (per_minute * 60)) as u32,
            minutes: ((nominal / per_minute) % 60) as u32,
            seconds: ((nominal / u64::from(rate.nominal_fps())) % 60) as u32,
            frames: (nominal % u64::from(rate.nominal_fps())) as u32,
            rate,
        }
    }

    /// The reading after the clock has counted the given number of frames.
    ///
    /// The count wraps at the end of the day.
    pub fn add_frames(self, delta: i64) -> Timecode {
        let day = self.rate.frames_per_day() as i64;
        let moved = (self.frames_since_midnight() as i64 + delta).rem_euclid(day);
        Timecode::from_frames(self.rate, moved as u64)
    }

    /// The seconds the wall clock has passed since midnight when the clock
    /// reads this.
    ///
    /// A plain clock runs slow against the wall clock: the reading
    /// `00:01:00:00` on a 29.97 camera comes a fraction of a second after
    /// the minute starts. A clock that skips numbers keeps the hour honest,
    /// so its minutes are exactly a minute long.
    pub fn elapsed_seconds(self) -> f64 {
        let rate = self.rate;
        if !rate.is_drop_frame() {
            return self.frames_since_midnight() as f64 * f64::from(rate.den) / f64::from(rate.num);
        }
        let per_ten = rate.frames_per_ten_minutes();
        let full_minute = rate.nominal_frames_per_minute();
        let skipped_minute = full_minute - u64::from(rate.drop_count());
        let ordinal = self.frames_since_midnight();
        let blocks = ordinal / per_ten;
        let within = ordinal % per_ten;
        let mut seconds = blocks as f64 * 600.0;
        if within < full_minute {
            seconds += within as f64 * 60.0 / full_minute as f64;
        } else {
            seconds += 60.0;
            let rest = within - full_minute;
            let minute = rest / skipped_minute;
            let position = rest % skipped_minute + u64::from(rate.drop_count());
            seconds += minute as f64 * 60.0 + position as f64 * 60.0 / skipped_minute as f64;
        }
        seconds
    }

    /// The seconds between this reading and another, wrapped to half a day.
    ///
    /// The two readings may sit on either side of midnight; the result is
    /// the shorter of the two ways around the day.
    pub fn seconds_from(self, other: Timecode) -> f64 {
        let mut difference = self.elapsed_seconds() - other.elapsed_seconds();
        if difference > 43_200.0 {
            difference -= 86_400.0;
        }
        if difference < -43_200.0 {
            difference += 86_400.0;
        }
        difference
    }
}

/// Reads one part of a clock reading.
fn field(text: &str, part: &str, whole: &str) -> Result<u32, SyncError> {
    text.trim()
        .parse::<u32>()
        .map_err(|_| SyncError::Settings(format!("the reading {whole:?} has no {part}")))
}

/// The number the clock counts with no numbers skipped, from the number of
/// frames the clock has shown.
fn drop_frame_nominal(rate: FrameRate, frames: u64) -> u64 {
    let per_ten = rate.frames_per_ten_minutes();
    let full_minute = rate.nominal_frames_per_minute();
    let skipped_minute = full_minute - u64::from(rate.drop_count());
    let blocks = frames / per_ten;
    let within = frames % per_ten;
    let mut nominal = frames + u64::from(rate.drop_count()) * 9 * blocks;
    if within >= full_minute {
        let rest = within - full_minute;
        let elapsed = rest / skipped_minute + 1;
        nominal += u64::from(rate.drop_count()) * elapsed;
    }
    nominal
}

// ---------------------------------------------------------------------------
// The angles
// ---------------------------------------------------------------------------

/// The kind of a mark the operator sets on a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkerKind {
    /// The point the recording is measured from.
    InPoint,
    /// The slate the operator claps.
    Slate,
    /// The clap the operator makes.
    Clap,
    /// A note the operator leaves.
    Cue,
}

/// A named point on an angle's own timeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Marker {
    /// The name the operator gave the mark.
    pub name: String,
    /// The frame the mark sits on, counted from the start of the angle.
    pub frame: u64,
    /// The kind of the mark.
    pub kind: MarkerKind,
}

impl Marker {
    /// A named point on an angle's own timeline.
    pub fn new(name: &str, frame: u64, kind: MarkerKind) -> Marker {
        Marker {
            name: name.to_string(),
            frame,
            kind,
        }
    }
}

/// One camera in the group.
#[derive(Clone, Debug)]
pub struct Angle {
    name: String,
    rate: FrameRate,
    sample_rate: u32,
    timecode: Option<Timecode>,
    samples: Vec<f32>,
    markers: Vec<Marker>,
}

impl Angle {
    /// A camera with a clock and a sound rate.
    pub fn new(name: &str, rate: FrameRate, sample_rate: u32) -> Result<Angle, SyncError> {
        if name.trim().is_empty() {
            return Err(SyncError::Settings("an angle needs a name".to_string()));
        }
        if sample_rate == 0 {
            return Err(SyncError::Settings(
                "an angle needs a sound rate above zero".to_string(),
            ));
        }
        Ok(Angle {
            name: name.to_string(),
            rate,
            sample_rate,
            timecode: None,
            samples: Vec::new(),
            markers: Vec::new(),
        })
    }

    /// The camera with a clock reading.
    pub fn with_timecode(mut self, timecode: Timecode) -> Angle {
        self.timecode = Some(timecode);
        self
    }

    /// The camera with the sound the solver measures against.
    pub fn with_audio(mut self, samples: Vec<f32>) -> Angle {
        self.samples = samples;
        self
    }

    /// The camera with a mark on it.
    pub fn with_marker(mut self, marker: Marker) -> Angle {
        self.markers.push(marker);
        self
    }

    /// The name of the camera.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The frame rate of the camera.
    pub fn rate(&self) -> FrameRate {
        self.rate
    }

    /// The rate of the camera's sound, in samples a second.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The clock reading of the camera, when it has one.
    pub fn timecode(&self) -> Option<Timecode> {
        self.timecode
    }

    /// The sound of the camera.
    pub fn audio(&self) -> &[f32] {
        &self.samples
    }

    /// The marks on the camera.
    pub fn markers(&self) -> &[Marker] {
        &self.markers
    }

    /// The mark with the given name.
    pub fn marker(&self, name: &str) -> Option<&Marker> {
        self.markers.iter().find(|marker| marker.name == name)
    }

    /// The in-point of the camera, when it has one.
    pub fn in_point(&self) -> Option<&Marker> {
        self.markers
            .iter()
            .find(|marker| marker.kind == MarkerKind::InPoint)
    }
}

// ---------------------------------------------------------------------------
// The sound
// ---------------------------------------------------------------------------

/// The settings the sound solver runs with.
///
/// Every number here is the caller's: the solver applies no bound of its
/// own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SyncSettings {
    /// The longest lag the solver searches, in samples.
    pub max_lag: usize,
    /// The length of one analysis window, in samples.
    pub window: usize,
    /// The step between two analysis windows, in samples.
    pub hop: usize,
    /// The smallest overlap two signals must share for a lag to count.
    pub min_overlap: usize,
    /// The smallest correlation the solver accepts as a match.
    pub min_correlation: f64,
    /// The smallest gap between the best match and the runner-up.
    pub min_margin: f64,
}

impl SyncSettings {
    /// The settings the solver runs with.
    pub fn new(
        max_lag: usize,
        window: usize,
        hop: usize,
        min_overlap: usize,
        min_correlation: f64,
        min_margin: f64,
    ) -> Result<SyncSettings, SyncError> {
        if max_lag == 0 {
            return Err(SyncError::Settings(
                "the search must reach at least one lag".to_string(),
            ));
        }
        if window < 2 {
            return Err(SyncError::Settings(
                "a window must hold at least two samples".to_string(),
            ));
        }
        if hop == 0 {
            return Err(SyncError::Settings(
                "the windows must move by at least one sample".to_string(),
            ));
        }
        if min_overlap == 0 {
            return Err(SyncError::Settings(
                "the signals must share at least one sample".to_string(),
            ));
        }
        if !min_correlation.is_finite() || !(-1.0..=1.0).contains(&min_correlation) {
            return Err(SyncError::Settings(
                "the smallest correlation must lie between minus one and one".to_string(),
            ));
        }
        if !min_margin.is_finite() || min_margin < 0.0 {
            return Err(SyncError::Settings(
                "the smallest gap must be a number above zero".to_string(),
            ));
        }
        Ok(SyncSettings {
            max_lag,
            window,
            hop,
            min_overlap,
            min_correlation,
            min_margin,
        })
    }
}

/// How far one recording sits from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetEstimate {
    /// The sample of the reference that lines up with the first sample of the
    /// target. A positive value means the target runs behind the reference.
    pub offset_samples: f64,
    /// The part of the offset that lies between two samples.
    pub sub_sample: f64,
    /// The correlation at the best lag, between minus one and one.
    pub correlation: f64,
    /// The gap between the best match and the runner-up.
    pub margin: f64,
}

/// How far one recording sits from another, and how fast that distance grows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriftEstimate {
    /// The lag between the two recordings at the first sample of the target.
    pub offset_samples: f64,
    /// The change of the lag per sample of the target. A positive value
    /// means the target runs faster than the reference.
    pub drift: f64,
    /// The correlation of the best window.
    pub correlation: f64,
    /// The number of windows the fit used.
    pub windows: usize,
    /// The largest distance between a measured lag and the fitted line.
    pub residual: f64,
}

/// The solver that finds how far one recording sits from another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AudioSolver {
    settings: SyncSettings,
}

impl AudioSolver {
    /// A solver that runs with the given settings.
    pub fn new(settings: SyncSettings) -> Result<AudioSolver, SyncError> {
        Ok(AudioSolver { settings })
    }

    /// The settings the solver runs with.
    pub fn settings(&self) -> &SyncSettings {
        &self.settings
    }

    /// The correlation of the target against the reference over every lag the
    /// settings allow.
    ///
    /// The first value is the lag of minus the longest lag the caller asked
    /// for, and the last is the longest lag. A lag whose signals share too
    /// little to compare carries no value at all.
    pub fn correlation(&self, reference: &[f32], target: &[f32]) -> Result<Vec<f64>, SyncError> {
        correlation_surface(
            reference,
            target,
            -(self.settings.max_lag as i64),
            self.settings.max_lag as i64,
            self.settings.min_overlap,
        )
    }

    /// How far the target sits from the reference.
    ///
    /// The offset is the sample of the reference that lines up with the first
    /// sample of the target. The estimate is refused when the best match is
    /// weaker than the caller accepts, and when the runner-up is too close
    /// behind the best match to tell the two apart.
    pub fn estimate(&self, reference: &[f32], target: &[f32]) -> Result<OffsetEstimate, SyncError> {
        let surface = self.correlation(reference, target)?;
        let (best, peak) = peak_of(&surface);
        if !peak.is_finite() {
            return Err(SyncError::Comparison(
                "the two signals share too little to compare".to_string(),
            ));
        }
        if peak < self.settings.min_correlation {
            return Err(SyncError::Comparison(format!(
                "the best match reaches {peak:.4}, below the {:.4} the caller accepts",
                self.settings.min_correlation
            )));
        }
        let runner = runner_up(&surface, best);
        let margin = peak - runner;
        if margin < self.settings.min_margin {
            return Err(SyncError::Comparison(format!(
                "the best match leads the runner-up by {margin:.4}, below the {:.4} the caller accepts",
                self.settings.min_margin
            )));
        }
        let sub_sample = if best > 0 && best + 1 < surface.len() {
            parabola(surface[best - 1], peak, surface[best + 1])
        } else {
            0.0
        };
        let lag = -(self.settings.max_lag as i64) + best as i64;
        Ok(OffsetEstimate {
            offset_samples: lag as f64 + sub_sample,
            sub_sample,
            correlation: peak,
            margin,
        })
    }

    /// How far the target sits from the reference, and how fast that
    /// distance grows.
    ///
    /// The solver measures the lag over windows of the recording and fits a
    /// line through the measurements. The offset is the lag at the first
    /// sample of the target and the drift is the change of the lag per
    /// sample of the target. The search range must cover the drift across one
    /// window, or a window that has moved further than the range cannot be
    /// found.
    ///
    /// A recording whose clock drifts has a broad peak over the whole
    /// comparison, so the first window is searched from the peak without the
    /// caller's thresholds, and the thresholds are applied to the windows
    /// themselves.
    pub fn estimate_with_drift(
        &self,
        reference: &[f32],
        target: &[f32],
    ) -> Result<DriftEstimate, SyncError> {
        let window = self.settings.window;
        if target.len() < window {
            return Err(SyncError::Comparison(format!(
                "the target holds {} samples, shorter than one window of {window}",
                target.len()
            )));
        }
        let surface = self.correlation(reference, target)?;
        let (best, peak) = peak_of(&surface);
        if !peak.is_finite() {
            return Err(SyncError::Comparison(
                "the two signals share too little to compare".to_string(),
            ));
        }
        let prediction = -(self.settings.max_lag as i64) + best as i64;
        let mut points: Vec<(f64, f64)> = Vec::new();
        let mut correlation = f64::NEG_INFINITY;
        let mut start = 0usize;
        let half = window as i64 / 2;
        while start + window <= target.len() {
            // A window whose content drifts across it is measured at its
            // middle, so the window is placed around the middle and the
            // measurement is held against the middle.
            let middle = start as i64 + half;
            let predicted = if points.is_empty() {
                middle + prediction
            } else {
                let (offset, drift, _) = fit_line(&points);
                (middle as f64 + offset + drift * middle as f64).round() as i64
            };
            let reach = self.settings.max_lag as i64;
            let low = predicted - reach - half;
            let high = predicted + half + reach;
            if low < reference.len() as i64 && high > 0 {
                let from = low.max(0) as usize;
                let to = (high.min(reference.len() as i64)).max(0) as usize;
                if to > from {
                    let region = &reference[from..to];
                    let samples = &target[start..start + window];
                    let last = (predicted + reach - from as i64).min((to - from) as i64);
                    let surface = correlation_surface(
                        region,
                        samples,
                        0,
                        last.max(0),
                        self.settings.min_overlap,
                    )?;
                    let (best, peak) = peak_of(&surface);
                    if peak.is_finite() {
                        let runner = runner_up(&surface, best);
                        if peak - runner >= self.settings.min_margin {
                            // The measurement holds the part of a sample the
                            // window sits between, so the fit is not held to
                            // the whole sample.
                            let part = if best > 0 && best + 1 < surface.len() {
                                parabola(surface[best - 1], peak, surface[best + 1])
                            } else {
                                0.0
                            };
                            let absolute = from as i64 + best as i64;
                            points.push((middle as f64, absolute as f64 + part - start as f64));
                            if peak > correlation {
                                correlation = peak;
                            }
                        }
                    }
                }
            }
            start += self.settings.hop;
        }
        if correlation < self.settings.min_correlation {
            return Err(SyncError::Comparison(format!(
                "the best window reaches {correlation:.4}, below the {:.4} the caller accepts",
                self.settings.min_correlation
            )));
        }
        if points.is_empty() {
            return Err(SyncError::Comparison(
                "no window of the target lies inside the reference".to_string(),
            ));
        }
        let (offset, drift, residual) = fit_line(&points);
        Ok(DriftEstimate {
            offset_samples: offset,
            drift,
            correlation,
            windows: points.len(),
            residual,
        })
    }
}

/// The best value of a surface and where it sits.
fn peak_of(surface: &[f64]) -> (usize, f64) {
    let mut best = 0usize;
    let mut peak = f64::NEG_INFINITY;
    for (index, value) in surface.iter().enumerate() {
        if *value > peak {
            peak = *value;
            best = index;
        }
    }
    (best, peak)
}

/// The best value of a surface outside the neighbourhood of the peak.
fn runner_up(surface: &[f64], best: usize) -> f64 {
    let mut runner = f64::NEG_INFINITY;
    for (index, value) in surface.iter().enumerate() {
        if index + 1 >= best && index <= best + 1 {
            continue;
        }
        if *value > runner {
            runner = *value;
        }
    }
    runner
}

/// The part of a sample a peak sits between two whole samples.
///
/// The vertex of the curve through three neighbours gives the part of a
/// sample, and it never reaches half a sample either side of the sample it
/// sits on.
fn parabola(left: f64, middle: f64, right: f64) -> f64 {
    let denominator = left - 2.0 * middle + right;
    if denominator.abs() < f64::EPSILON {
        return 0.0;
    }
    let vertex = 0.5 * (left - right) / denominator;
    vertex.clamp(-0.5, 0.5)
}

/// Fits a line through the measured lags.
///
/// The result is the lag at the first sample of the target, the change of
/// the lag per sample, and the largest distance between a measurement and
/// the line.
fn fit_line(points: &[(f64, f64)]) -> (f64, f64, f64) {
    let count = points.len() as f64;
    if count < 2.0 {
        let (offset, drift) = (points[0].1, 0.0);
        return (offset, drift, 0.0);
    }
    let mean_x = points.iter().map(|(x, _)| x).sum::<f64>() / count;
    let mean_y = points.iter().map(|(_, y)| y).sum::<f64>() / count;
    let covariance: f64 = points
        .iter()
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum();
    let variance: f64 = points
        .iter()
        .map(|(x, _)| (x - mean_x) * (x - mean_x))
        .sum();
    let drift = if variance > 0.0 {
        covariance / variance
    } else {
        0.0
    };
    let offset = mean_y - drift * mean_x;
    let residual = points
        .iter()
        .map(|(x, y)| (y - (offset + drift * x)).abs())
        .fold(0.0f64, f64::max);
    (offset, drift, residual)
}

/// The normalized correlation of the target against the reference.
///
/// The surface holds one value per lag, from the first lag asked for to the
/// last. A lag is the index of the reference that lines up with the first
/// sample of the target, so a negative lag means the target started before
/// the reference. Every value is the correlation of the two signals divided
/// by the size of the part they share, so a lag whose signals share almost
/// nothing is not compared with a lag whose signals share a lot.
fn correlation_surface(
    reference: &[f32],
    target: &[f32],
    from: i64,
    to: i64,
    min_overlap: usize,
) -> Result<Vec<f64>, SyncError> {
    let reference_len = reference.len();
    let target_len = target.len();
    if reference_len == 0 || target_len == 0 {
        return Err(SyncError::Comparison(
            "one of the recordings is empty".to_string(),
        ));
    }
    if to < from {
        return Err(SyncError::Comparison(
            "the search reaches backwards".to_string(),
        ));
    }
    let size = (reference_len + target_len).next_power_of_two();
    let mut reference_real = vec![0.0f64; size];
    let mut reference_imag = vec![0.0f64; size];
    let mut target_real = vec![0.0f64; size];
    let mut target_imag = vec![0.0f64; size];
    for (index, sample) in reference.iter().enumerate() {
        reference_real[index] = f64::from(*sample);
    }
    for (index, sample) in target.iter().enumerate() {
        target_real[index] = f64::from(*sample);
    }
    fft(&mut reference_real, &mut reference_imag);
    fft(&mut target_real, &mut target_imag);
    for index in 0..size {
        let a_real = target_real[index];
        let a_imag = target_imag[index];
        let b_real = reference_real[index];
        let b_imag = reference_imag[index];
        target_real[index] = a_real * b_real + a_imag * b_imag;
        target_imag[index] = a_real * b_imag - a_imag * b_real;
    }
    ifft(&mut target_real, &mut target_imag);

    let mut reference_energy = vec![0.0f64; reference_len + 1];
    for (index, sample) in reference.iter().enumerate() {
        reference_energy[index + 1] =
            reference_energy[index] + f64::from(*sample) * f64::from(*sample);
    }
    let mut target_energy = vec![0.0f64; target_len + 1];
    for (index, sample) in target.iter().enumerate() {
        target_energy[index + 1] = target_energy[index] + f64::from(*sample) * f64::from(*sample);
    }

    let mut surface = Vec::with_capacity((to - from + 1) as usize);
    for lag in from..=to {
        let (overlap, reference_sum, target_sum) = if lag >= 0 {
            if lag as usize >= reference_len {
                (0usize, 0.0f64, 0.0f64)
            } else {
                let length = target_len.min(reference_len - lag as usize);
                (
                    length,
                    reference_energy[length + lag as usize] - reference_energy[lag as usize],
                    target_energy[length],
                )
            }
        } else {
            let first = (-lag) as usize;
            if first >= target_len {
                (0usize, 0.0f64, 0.0f64)
            } else {
                let length = (target_len - first).min(reference_len);
                (
                    length,
                    reference_energy[length],
                    target_energy[first + length] - target_energy[first],
                )
            }
        };
        let value = if overlap < min_overlap || reference_sum <= 0.0 || target_sum <= 0.0 {
            f64::NEG_INFINITY
        } else {
            let index = ((lag % size as i64) + size as i64) as usize % size;
            target_real[index] / (reference_sum * target_sum).sqrt()
        };
        surface.push(value);
    }
    Ok(surface)
}

/// An in-place iterative radix-two fast Fourier transform.
///
/// The length must be a power of two. The transform is the analysis
/// direction: positive frequencies land in the first half of the buffer.
fn fft(real: &mut [f64], imag: &mut [f64]) {
    let n = real.len();
    debug_assert!(n.is_power_of_two());
    debug_assert_eq!(n, imag.len());
    let mut bits = 0;
    let mut value = 1;
    while value < n {
        bits += 1;
        value <<= 1;
    }
    let mut reversed = vec![0usize; n];
    for index in 0..n {
        let mut source = index;
        let mut target = 0;
        for _ in 0..bits {
            target = (target << 1) | (source & 1);
            source >>= 1;
        }
        reversed[index] = target;
    }
    for index in 0..n {
        if index < reversed[index] {
            real.swap(index, reversed[index]);
            imag.swap(index, reversed[index]);
        }
    }
    let mut length = 2;
    while length <= n {
        let angle = -std::f64::consts::TAU / length as f64;
        let (step_real, step_imag) = (angle.cos(), angle.sin());
        let mut start = 0;
        while start < n {
            let mut twiddle_real = 1.0;
            let mut twiddle_imag = 0.0;
            for offset in 0..length / 2 {
                let left = start + offset;
                let right = left + length / 2;
                let a_real = real[left];
                let a_imag = imag[left];
                let b_real = twiddle_real * real[right] - twiddle_imag * imag[right];
                let b_imag = twiddle_real * imag[right] + twiddle_imag * real[right];
                real[left] = a_real + b_real;
                imag[left] = a_imag + b_imag;
                real[right] = a_real - b_real;
                imag[right] = a_imag - b_imag;
                let next_real = twiddle_real * step_real - twiddle_imag * step_imag;
                twiddle_imag = twiddle_real * step_imag + twiddle_imag * step_real;
                twiddle_real = next_real;
            }
            start += length;
        }
        length <<= 1;
    }
}

/// The inverse of [`fft`]: the conjugate transform divided by the length.
fn ifft(real: &mut [f64], imag: &mut [f64]) {
    for value in imag.iter_mut() {
        *value = -*value;
    }
    fft(real, imag);
    for value in imag.iter_mut() {
        *value = -*value;
    }
    let n = real.len() as f64;
    for index in 0..real.len() {
        real[index] /= n;
        imag[index] /= n;
    }
}

// ---------------------------------------------------------------------------
// The alignment
// ---------------------------------------------------------------------------

/// Where an alignment came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignmentSource {
    /// The group has not been lined up yet.
    None,
    /// The clocks of the cameras lined them up.
    Timecode,
    /// The marks the operator set lined them up.
    Markers,
    /// The sound lined them up.
    Audio,
}

/// Where every angle sits relative to the master.
///
/// The offset of an angle is the master frame that lines up with the first
/// frame of that angle. A positive offset means the angle started later than
/// the master.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alignment {
    /// The angle the offsets are measured from.
    pub master: usize,
    /// Where the alignment came from.
    pub source: AlignmentSource,
    /// The offset of every angle, in master frames.
    pub frame_offsets: Vec<i64>,
}

impl Alignment {
    /// The offset of an angle, in master frames.
    pub fn offset(&self, angle: usize) -> Option<i64> {
        self.frame_offsets.get(angle).copied()
    }
}

/// Where every angle's sound sits relative to the master's sound.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioAlignment {
    /// The offset of every angle, in the samples of that angle.
    pub sample_offsets: Vec<i64>,
    /// The change of the lag per sample of every angle.
    pub drift: Vec<f64>,
    /// The difference between the clock of every angle and the clock of the
    /// master, as a fraction of the rate.
    pub rate_error: Vec<f64>,
}

// ---------------------------------------------------------------------------
// The cut
// ---------------------------------------------------------------------------

/// What a change to the cut list does to the rest of the recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimelineMode {
    /// A change moves the rest of the recording with it.
    Ripple,
    /// A change is written over the rest of the recording.
    Overwrite,
}

/// One cut in the live recording: the angle that takes over and the frame it
/// takes over at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cut {
    /// The angle on program.
    pub angle: usize,
    /// The frame the cut starts at, on the master timeline.
    pub start: u64,
}

/// One segment of the single-track program the recording flattens into.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditSegment {
    /// The angle the segment shows.
    pub angle: usize,
    /// The frame the segment starts at, on the program timeline.
    pub program_start: u64,
    /// The frames the segment runs.
    pub frames: u64,
    /// The frame the segment starts at on the angle's own recording.
    ///
    /// The cut list does not know how the angles are lined up, so the cut
    /// list leaves this at zero and the group fills it in.
    pub source_start: i64,
}

/// The cut list of a live recording.
///
/// The list holds the points where the angle on program changes. The
/// recording runs from frame zero to the live edge, and the last cut runs
/// to that edge.
#[derive(Clone, Debug)]
pub struct CutList {
    rate: FrameRate,
    cuts: Vec<Cut>,
    end: u64,
    mode: TimelineMode,
}

impl CutList {
    /// A cut list for a recording on the given frame rate.
    pub fn new(rate: FrameRate) -> CutList {
        CutList {
            rate,
            cuts: Vec::new(),
            end: 0,
            mode: TimelineMode::Ripple,
        }
    }

    /// The frame rate of the recording.
    pub fn rate(&self) -> FrameRate {
        self.rate
    }

    /// Sets the frame rate of the recording.
    pub fn set_rate(&mut self, rate: FrameRate) {
        self.rate = rate;
    }

    /// What a change to the list does to the rest of the recording.
    pub fn mode(&self) -> TimelineMode {
        self.mode
    }

    /// Sets what a change to the list does to the rest of the recording.
    pub fn set_mode(&mut self, mode: TimelineMode) {
        self.mode = mode;
    }

    /// The live edge of the recording.
    pub fn end(&self) -> u64 {
        self.end
    }

    /// Moves the live edge of the recording.
    ///
    /// The edge cannot fall before the last cut.
    pub fn set_end(&mut self, end: u64) -> Result<(), SyncError> {
        if let Some(last) = self.cuts.last() {
            if end < last.start {
                return Err(SyncError::Group(format!(
                    "the live edge at {end} falls before the last cut at {}",
                    last.start
                )));
            }
        }
        self.end = end;
        Ok(())
    }

    /// The cuts of the recording.
    pub fn cuts(&self) -> &[Cut] {
        &self.cuts
    }

    /// Puts an angle on program at the start of the recording.
    pub fn start_with(&mut self, angle: usize) -> Result<(), SyncError> {
        if !self.cuts.is_empty() {
            return Err(SyncError::Group(
                "the recording already has an angle on program".to_string(),
            ));
        }
        self.cuts.push(Cut { angle, start: 0 });
        Ok(())
    }

    /// Cuts to an angle at a frame.
    ///
    /// The cut cannot land before the last cut of the recording.
    pub fn cut_at(&mut self, angle: usize, at: u64) -> Result<(), SyncError> {
        let Some(last) = self.cuts.last() else {
            return Err(SyncError::Group(
                "the recording has no angle on program yet".to_string(),
            ));
        };
        if at < last.start {
            return Err(SyncError::Group(format!(
                "the cut at {at} lands before the last cut at {}",
                last.start
            )));
        }
        if at == last.start {
            self.cuts.pop();
            self.cuts.push(Cut { angle, start: at });
        } else {
            self.cuts.push(Cut { angle, start: at });
        }
        if at > self.end {
            self.end = at;
        }
        Ok(())
    }

    /// Sets how long the segment at an index runs.
    ///
    /// In ripple mode the rest of the recording moves with the change. In
    /// overwrite mode the change is written over the rest of the recording:
    /// a longer segment takes the frames that follow it, and a shorter one
    /// hands them to the angle that follows.
    pub fn trim(&mut self, index: usize, frames: u64) -> Result<(), SyncError> {
        let Some(cut) = self.cuts.get(index).copied() else {
            return Err(SyncError::Group(format!(
                "the recording has no segment at {index}"
            )));
        };
        let old_end = self.segment_end(index);
        let new_end = cut.start + frames;
        match self.mode {
            TimelineMode::Ripple => {
                let shift = new_end as i64 - old_end as i64;
                for later in self.cuts.iter_mut().skip(index + 1) {
                    later.start = (later.start as i64 + shift).max(0) as u64;
                }
                self.end = (self.end as i64 + shift).max(0) as u64;
            }
            TimelineMode::Overwrite => {
                // The cuts that fall inside the new span are written over.
                self.cuts
                    .retain(|later| later.start <= cut.start || later.start > new_end);
                if new_end < old_end {
                    // The frames the shorter segment gave up belong to the
                    // angle that follows.
                    if let Some(next) = self.cuts.get_mut(index + 1) {
                        next.start = new_end;
                    } else {
                        self.end = new_end;
                    }
                } else if new_end > self.end {
                    self.end = new_end;
                }
            }
        }
        Ok(())
    }

    /// The frame the segment at an index ends at.
    pub fn segment_end(&self, index: usize) -> u64 {
        match self.cuts.get(index + 1) {
            Some(next) => next.start,
            None => self.end,
        }
    }

    /// The cut on program at a frame.
    pub fn cut_at_frame(&self, frame: u64) -> Option<&Cut> {
        let mut found = None;
        for cut in &self.cuts {
            if cut.start <= frame {
                found = Some(cut);
            } else {
                break;
            }
        }
        found
    }

    /// The single-track program the recording flattens into.
    ///
    /// The source frame of every segment is left at zero: only the group
    /// knows how the angles are lined up.
    pub fn segments(&self) -> Vec<EditSegment> {
        let mut segments = Vec::with_capacity(self.cuts.len());
        for index in 0..self.cuts.len() {
            let cut = self.cuts[index];
            let end = self.segment_end(index);
            if end > cut.start {
                segments.push(EditSegment {
                    angle: cut.angle,
                    program_start: cut.start,
                    frames: end - cut.start,
                    source_start: 0,
                });
            }
        }
        segments
    }

    /// A cut list built from the segments of a program.
    ///
    /// The segments must follow one another without a gap, and the list is
    /// refused when they do not.
    pub fn from_segments(rate: FrameRate, segments: &[EditSegment]) -> Result<CutList, SyncError> {
        let mut list = CutList::new(rate);
        let mut end = 0u64;
        for segment in segments {
            if segment.frames == 0 {
                continue;
            }
            if segment.program_start != end {
                return Err(SyncError::Group(format!(
                    "the segment at {} does not follow the segment that ends at {end}",
                    segment.program_start
                )));
            }
            list.cuts.push(Cut {
                angle: segment.angle,
                start: segment.program_start,
            });
            end = segment.program_start + segment.frames;
        }
        list.end = end;
        Ok(list)
    }
}

// ---------------------------------------------------------------------------
// The audio
// ---------------------------------------------------------------------------

/// How the program sound follows the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioRouting {
    /// The sound comes from the angle on program.
    FollowVideo,
    /// The sound stays on the master angle for the whole program.
    MasterLock,
}

/// The sound heard at one moment of the program.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMix {
    /// The angle and the gain of every source that is heard.
    pub sources: Vec<(usize, f64)>,
}

impl AudioMix {
    /// The gain of one angle in the mix.
    pub fn gain(&self, angle: usize) -> f64 {
        self.sources
            .iter()
            .find(|(source, _)| *source == angle)
            .map(|(_, gain)| *gain)
            .unwrap_or(0.0)
    }
}

// ---------------------------------------------------------------------------
// The group
// ---------------------------------------------------------------------------

/// A group of cameras that record the same event.
///
/// The group holds the angles, the alignment between them, the cut list of
/// the live recording and the way the program sound is routed. It holds no
/// limit on how many angles it carries.
#[derive(Clone, Debug)]
pub struct SyncGroup {
    angles: Vec<Angle>,
    master: usize,
    alignment: Alignment,
    audio: AudioAlignment,
    cuts: CutList,
    routing: AudioRouting,
    crossfade_frames: u64,
}

impl SyncGroup {
    /// A group with no angles.
    ///
    /// The cut list follows the rate of the first angle the group takes,
    /// and the rate of the master angle after that.
    pub fn new() -> SyncGroup {
        SyncGroup {
            angles: Vec::new(),
            master: 0,
            alignment: Alignment {
                master: 0,
                source: AlignmentSource::None,
                frame_offsets: Vec::new(),
            },
            audio: AudioAlignment {
                sample_offsets: Vec::new(),
                drift: Vec::new(),
                rate_error: Vec::new(),
            },
            cuts: CutList::new(FrameRate::FPS_25),
            routing: AudioRouting::FollowVideo,
            crossfade_frames: 0,
        }
    }

    /// Adds a camera to the group.
    pub fn add_angle(&mut self, angle: Angle) {
        if self.angles.is_empty() {
            self.cuts.set_rate(angle.rate());
        }
        self.angles.push(angle);
        self.frame_offsets_push(0);
        self.audio.sample_offsets.push(0);
        self.audio.drift.push(0.0);
        self.audio.rate_error.push(0.0);
    }

    /// The number of angles in the group.
    pub fn angle_count(&self) -> usize {
        self.angles.len()
    }

    /// One angle of the group.
    pub fn angle(&self, index: usize) -> Result<&Angle, SyncError> {
        self.angles.get(index).ok_or_else(|| {
            SyncError::Group(format!(
                "the group holds {} angles, not an angle at {index}",
                self.angles.len()
            ))
        })
    }

    /// The angle every other angle is measured from.
    pub fn master(&self) -> usize {
        self.master
    }

    /// Sets the angle every other angle is measured from.
    pub fn set_master(&mut self, index: usize) -> Result<(), SyncError> {
        let rate = self.angle(index)?.rate();
        self.master = index;
        self.alignment.master = index;
        self.cuts.set_rate(rate);
        Ok(())
    }

    /// Where every angle sits relative to the master.
    pub fn alignment(&self) -> &Alignment {
        &self.alignment
    }

    /// Where every angle's sound sits relative to the master's sound.
    pub fn audio_alignment(&self) -> &AudioAlignment {
        &self.audio
    }

    /// Lines the cameras up by their clocks.
    ///
    /// Every angle must carry a clock reading, and the reading of every
    /// camera is compared against the master through the wall clock, so a
    /// camera whose clock skips numbers and a camera whose clock does not
    /// are lined up by the moment they show and not by the numbers they
    /// show.
    pub fn align_by_timecode(&mut self) -> Result<&Alignment, SyncError> {
        if self.angles.is_empty() {
            return Err(SyncError::Group("the group holds no angle".to_string()));
        }
        let master_clock = self.angles[self.master]
            .timecode
            .ok_or_else(|| SyncError::Group("the master angle has no clock".to_string()))?;
        let master_rate = self.angles[self.master].rate;
        let mut offsets = Vec::with_capacity(self.angles.len());
        for angle in &self.angles {
            let clock = angle.timecode.ok_or_else(|| {
                SyncError::Group(format!("the angle {} has no clock", angle.name))
            })?;
            let seconds = clock.seconds_from(master_clock);
            offsets.push((seconds * master_rate.exact_fps()).round() as i64);
        }
        self.alignment = Alignment {
            master: self.master,
            source: AlignmentSource::Timecode,
            frame_offsets: offsets,
        };
        Ok(&self.alignment)
    }

    /// Lines the cameras up by the marks the operator set.
    ///
    /// The marks are matched by name. Every mark the master carries that an
    /// angle also carries must give the same offset, or the marks on that
    /// angle disagree with each other and the alignment is refused.
    pub fn align_by_markers(&mut self) -> Result<&Alignment, SyncError> {
        if self.angles.is_empty() {
            return Err(SyncError::Group("the group holds no angle".to_string()));
        }
        let master_marks: Vec<Marker> = self.angles[self.master].markers.clone();
        if master_marks.is_empty() {
            return Err(SyncError::Group(
                "the master angle carries no mark to measure from".to_string(),
            ));
        }
        let mut offsets = Vec::with_capacity(self.angles.len());
        for angle in &self.angles {
            let mut measured: Vec<i64> = Vec::new();
            for mark in &master_marks {
                if let Some(own) = angle.marker(&mark.name) {
                    measured.push(mark.frame as i64 - own.frame as i64);
                }
            }
            let Some(first) = measured.first().copied() else {
                return Err(SyncError::Group(format!(
                    "the angle {} carries no mark the master carries",
                    angle.name
                )));
            };
            if measured.iter().any(|offset| *offset != first) {
                return Err(SyncError::Group(format!(
                    "the marks on the angle {} disagree with one another",
                    angle.name
                )));
            }
            offsets.push(first);
        }
        self.alignment = Alignment {
            master: self.master,
            source: AlignmentSource::Markers,
            frame_offsets: offsets,
        };
        Ok(&self.alignment)
    }

    /// Lines the cameras up by the in-point the operator set on each of
    /// them.
    ///
    /// The master must carry an in-point and every angle must carry one, and
    /// the offset of an angle is the distance from its in-point to the
    /// in-point of the master.
    pub fn align_by_in_point(&mut self) -> Result<&Alignment, SyncError> {
        if self.angles.is_empty() {
            return Err(SyncError::Group("the group holds no angle".to_string()));
        }
        let master_point = self.angles[self.master]
            .in_point()
            .ok_or_else(|| SyncError::Group("the master angle has no in-point".to_string()))?;
        let mut offsets = Vec::with_capacity(self.angles.len());
        for angle in &self.angles {
            let point = angle.in_point().ok_or_else(|| {
                SyncError::Group(format!("the angle {} has no in-point", angle.name))
            })?;
            offsets.push(master_point.frame as i64 - point.frame as i64);
        }
        self.alignment = Alignment {
            master: self.master,
            source: AlignmentSource::Markers,
            frame_offsets: offsets,
        };
        Ok(&self.alignment)
    }

    /// Lines the cameras up by their sound.
    ///
    /// The master angle's sound is the reference and every other angle is
    /// measured against it. The measurement gives the lag in samples and the
    /// drift between the two clocks; the lag becomes the offset of the angle
    /// in master frames, and the drift becomes the difference between the
    /// clock of the angle and the clock of the master.
    pub fn align_by_audio(
        &mut self,
        settings: &SyncSettings,
    ) -> Result<&AudioAlignment, SyncError> {
        if self.angles.is_empty() {
            return Err(SyncError::Group("the group holds no angle".to_string()));
        }
        let solver = AudioSolver::new(*settings)?;
        let master_samples = self.angles[self.master].samples.clone();
        let master_rate = self.angles[self.master].rate;
        let master_sample_rate = self.angles[self.master].sample_rate;
        let mut sample_offsets = Vec::with_capacity(self.angles.len());
        let mut drift = Vec::with_capacity(self.angles.len());
        let mut rate_error = Vec::with_capacity(self.angles.len());
        let mut frame_offsets = Vec::with_capacity(self.angles.len());
        for (index, angle) in self.angles.iter().enumerate() {
            if index == self.master {
                sample_offsets.push(0);
                drift.push(0.0);
                rate_error.push(0.0);
                frame_offsets.push(0);
                continue;
            }
            if angle.samples.is_empty() {
                return Err(SyncError::Group(format!(
                    "the angle {} carries no sound to measure",
                    angle.name
                )));
            }
            let measured = solver.estimate_with_drift(&master_samples, &angle.samples)?;
            let seconds = measured.offset_samples / f64::from(angle.sample_rate);
            frame_offsets.push((seconds * master_rate.exact_fps()).round() as i64);
            sample_offsets.push(measured.offset_samples.round() as i64);
            drift.push(measured.drift);
            rate_error.push(
                measured.drift * f64::from(angle.sample_rate) / f64::from(master_sample_rate),
            );
        }
        self.alignment = Alignment {
            master: self.master,
            source: AlignmentSource::Audio,
            frame_offsets,
        };
        self.audio = AudioAlignment {
            sample_offsets,
            drift,
            rate_error,
        };
        Ok(&self.audio)
    }

    /// The master frame that lines up with a frame of an angle.
    pub fn to_master(&self, angle: usize, frame: i64) -> Result<i64, SyncError> {
        let camera = self.angle(angle)?;
        let offset = self
            .alignment
            .frame_offsets
            .get(angle)
            .copied()
            .ok_or_else(|| SyncError::Group("the group has not been lined up yet".to_string()))?;
        let error = self.audio.rate_error.get(angle).copied().unwrap_or(0.0);
        let master_rate = self.angles[self.master].rate;
        let scaled =
            frame as f64 * (1.0 + error) * master_rate.exact_fps() / camera.rate.exact_fps();
        Ok(offset + scaled.round() as i64)
    }

    /// The frame of an angle that lines up with a master frame.
    pub fn to_angle(&self, angle: usize, master_frame: i64) -> Result<i64, SyncError> {
        let camera = self.angle(angle)?;
        let offset = self
            .alignment
            .frame_offsets
            .get(angle)
            .copied()
            .ok_or_else(|| SyncError::Group("the group has not been lined up yet".to_string()))?;
        let error = self.audio.rate_error.get(angle).copied().unwrap_or(0.0);
        let master_rate = self.angles[self.master].rate;
        let scaled = (master_frame - offset) as f64 * camera.rate.exact_fps()
            / (master_rate.exact_fps() * (1.0 + error));
        Ok(scaled.round() as i64)
    }

    /// The cut list of the live recording.
    pub fn cuts(&self) -> &CutList {
        &self.cuts
    }

    /// The cut list of the live recording.
    pub fn cuts_mut(&mut self) -> &mut CutList {
        &mut self.cuts
    }

    /// Sets the way the program sound is routed.
    ///
    /// The fade is the number of frames the sound of the angle that was on
    /// program takes to fade out while the sound of the angle that is on
    /// program fades in.
    pub fn set_routing(&mut self, routing: AudioRouting, crossfade_frames: u64) {
        self.routing = routing;
        self.crossfade_frames = crossfade_frames;
    }

    /// The way the program sound is routed.
    pub fn routing(&self) -> AudioRouting {
        self.routing
    }

    /// The single-track program the recording flattens into.
    ///
    /// Every segment carries the frame of the angle's own recording the
    /// program takes from, which follows the alignment of the group.
    pub fn flatten(&self) -> Result<Vec<EditSegment>, SyncError> {
        let mut segments = self.cuts.segments();
        for segment in &mut segments {
            segment.source_start = self.to_angle(segment.angle, segment.program_start as i64)?;
        }
        Ok(segments)
    }

    /// The sound heard at a frame of the program.
    ///
    /// When the sound follows the picture, the sound of the angle on program
    /// is heard, and the sound of the angle that was on program before the
    /// cut fades out over the fade. When the sound is locked to the master,
    /// the sound of the master is heard for the whole program.
    pub fn audio_mix_at(&self, master_frame: u64) -> Result<AudioMix, SyncError> {
        match self.routing {
            AudioRouting::MasterLock => Ok(AudioMix {
                sources: vec![(self.master, 1.0)],
            }),
            AudioRouting::FollowVideo => {
                let cut = self.cuts.cut_at_frame(master_frame).ok_or_else(|| {
                    SyncError::Group("the recording has no angle on program yet".to_string())
                })?;
                let mut sources = vec![(cut.angle, 1.0)];
                if self.crossfade_frames > 0 && cut.start > 0 {
                    let since = master_frame - cut.start;
                    if since < self.crossfade_frames {
                        let previous = self
                            .cuts
                            .cuts()
                            .iter()
                            .rev()
                            .find(|earlier| earlier.start < cut.start)
                            .map(|earlier| earlier.angle);
                        if let Some(previous) = previous {
                            let rise = (since + 1) as f64 / self.crossfade_frames as f64;
                            sources = vec![(previous, 1.0 - rise), (cut.angle, rise)];
                        }
                    }
                }
                Ok(AudioMix { sources })
            }
        }
    }

    /// Keeps the offsets of the group the same length as the angles.
    fn frame_offsets_push(&mut self, offset: i64) {
        self.alignment.frame_offsets.push(offset);
    }
}

impl Default for SyncGroup {
    fn default() -> SyncGroup {
        SyncGroup::new()
    }
}
