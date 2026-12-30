//! Display times use cumulative rational boundaries. Rounding each interval
//! separately would drift relative to audio, particularly at NTSC rates.
const NS: u128 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rate {
    Double,
    Source,
    Fixed(u32, u32),
}

fn reduce(mut n: u128, mut d: u128) -> Result<(u32, u32), String> {
    let error = "Invalid target_fps, expected a positive rate on a 32-bit media clock";
    if n == 0 || d == 0 {
        return Err(error.into());
    }
    let (mut a, mut b) = (n, d);
    while b > 0 {
        (a, b) = (b, a % b);
    }
    n /= a;
    d /= a;
    if n > d.saturating_mul(NS) {
        return Err(error.into());
    }
    Ok((
        n.try_into().map_err(|_| error)?,
        d.try_into().map_err(|_| error)?,
    ))
}

impl Rate {
    pub fn parse(raw: &str) -> Result<Self, String> {
        let raw = raw.trim();
        if raw.eq_ignore_ascii_case("double") {
            return Ok(Self::Double);
        }
        if raw.eq_ignore_ascii_case("source") {
            return Ok(Self::Source);
        }
        let integer = |s: &str| s.trim().parse::<u128>().map_err(|_| "Invalid target_fps");
        let (n, d) = if let Some((a, b)) = raw.split_once('/') {
            reduce(integer(a)?, integer(b)?)?
        } else if let Some((a, b)) = raw.split_once('.') {
            if !a.bytes().chain(b.bytes()).all(|c| c.is_ascii_digit()) || b.is_empty() {
                return Err("Invalid target_fps decimal".into());
            }
            let digits = b.trim_end_matches('0');
            let d = 10_u128
                .checked_pow(digits.len() as u32)
                .ok_or("Invalid target_fps precision")?;
            reduce(integer(&format!("{a}{digits}"))?, d)?
        } else {
            reduce(integer(raw)?, 1)?
        };
        Ok(Self::Fixed(n, d))
    }
}

fn boundary(i: usize, rate: (u32, u32)) -> Result<u64, String> {
    let (n, d) = (u128::from(rate.0), u128::from(rate.1));
    u64::try_from((i as u128 * d * NS + n / 2) / n).map_err(|_| "Video duration overflow".into())
}

pub struct Timeline {
    pub rate: (u32, u32),
    pub frames: usize,
    pub end_ns: u64,
    pub timescale: u32,
    pub delta: u32,
    source: Vec<u64>,
    mode: Rate,
}

impl Timeline {
    pub fn new(
        mode: Rate,
        fps: (u32, u32),
        count: usize,
        presentation: Option<&[u64]>,
    ) -> Result<Self, String> {
        let fps = reduce(fps.0.into(), fps.1.into())?;
        let len = count.checked_add(1).ok_or("Source length overflow")?;
        let mut source = Vec::new();
        source
            .try_reserve_exact(len)
            .map_err(|_| "Source clock allocation failed")?;
        match presentation {
            Some(pts) => source.extend_from_slice(pts),
            None => {
                for i in 0..len {
                    source.push(boundary(i, fps)?);
                }
            }
        }
        if count == 0
            || source.len() != len
            || source[0] != 0
            || source.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("Expected increasing video presentation times and a final end".into());
        }
        let end_ns = source[count];
        let (rate, frames) = match mode {
            Rate::Fixed(n, d) => {
                let rate = reduce(n.into(), d.into())?;
                // Only rounded starts strictly before the last end become pictures.
                let starts = ((2 * u128::from(end_ns) - 1) * u128::from(rate.0))
                    .div_ceil(2 * NS * u128::from(rate.1));
                (
                    rate,
                    usize::try_from(starts).map_err(|_| "Output picture count overflow")?,
                )
            }
            Rate::Double => (
                reduce(u128::from(fps.0) * 2, fps.1.into())?,
                count
                    .checked_mul(2)
                    .ok_or("Output picture count overflow")?,
            ),
            Rate::Source => (fps, count),
        };
        u32::try_from(frames).map_err(|_| "Picture count exceeds the movie sample table")?;
        let uniform = boundary(frames, rate)? == end_ns
            && (matches!(mode, Rate::Fixed(..))
                || source
                    .iter()
                    .enumerate()
                    .all(|(i, t)| boundary(i, fps) == Ok(*t)));
        let (timescale, delta) = if uniform {
            rate
        } else {
            // Exact nominal intervals and a clipped final sample for fixed
            // rates. Variable input clocks use the most precise safe tick.
            let longest = match mode {
                Rate::Fixed(..) => boundary(1, rate)?,
                _ => source.windows(2).map(|p| p[1] - p[0]).max().unwrap(),
            };
            let scale = (NS * u128::from(u32::MAX) / u128::from(longest)).min(NS) as u32;
            let factor = scale / rate.0;
            if matches!(mode, Rate::Fixed(..)) && factor > 0 {
                (
                    rate.0 * factor,
                    rate.1.checked_mul(factor).ok_or("Movie clock overflow")?,
                )
            } else {
                let delta = (u128::from(scale) * u128::from(rate.1) + u128::from(rate.0 / 2))
                    / u128::from(rate.0);
                (
                    scale,
                    u32::try_from(delta).map_err(|_| "Movie clock overflow")?,
                )
            }
        };
        if timescale == 0 || delta == 0 {
            return Err("Frame duration is outside the movie clock range".into());
        }
        Ok(Self {
            rate,
            frames,
            end_ns,
            timescale,
            delta,
            source,
            mode,
        })
    }

    pub fn start(&self, i: usize) -> u64 {
        if i == self.frames {
            return self.end_ns;
        }
        match self.mode {
            Rate::Source => self.source[i],
            Rate::Double if i % 2 == 0 => self.source[i / 2],
            Rate::Double => self.source[i / 2] + (self.source[i / 2 + 1] - self.source[i / 2]) / 2,
            // The last boundary has already been checked for overflow.
            Rate::Fixed(..) => boundary(i, self.rate).unwrap(),
        }
    }

    pub fn duration(&self, i: usize) -> Result<u32, String> {
        let ticks = |t: u64| (u128::from(t) * u128::from(self.timescale) + NS / 2) / NS;
        u32::try_from(ticks(self.start(i + 1)) - ticks(self.start(i)))
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| "Frame duration cannot be represented by the movie clock".into())
    }

    /// Locate the interval in presentation order. Hold the last picture
    /// through its entire duration, without extrapolating a phantom frame.
    pub fn sample(&self, i: usize) -> (usize, f32) {
        let t = self.start(i);
        let left = self.source.partition_point(|&v| v <= t) - 1;
        let span = self.source[left + 1] - self.source[left];
        let fraction = if left + 2 == self.source.len() {
            0.0
        } else {
            // The integer clock still places this instant strictly before
            // the next shot, even when rounding to f32 would produce 1.
            let phase = ((t - self.source[left]) as f64 / span as f64) as f32;
            phase.min(1.0_f32.next_down())
        };
        (left, fraction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rational_boundaries_do_not_gain_a_frame_or_lose_the_last_hold() {
        let t = Timeline::new(Rate::Fixed(60000, 1001), (30000, 1001), 30000, None).unwrap();
        assert_eq!((t.frames, t.end_ns), (60000, 1_001_000_000_000));
        assert_eq!(t.sample(59999), (29999, 0.0));
        assert!((0..t.frames).all(|i| t.duration(i) == Ok(1001)));
        let tail = Timeline::new(Rate::Fixed(30, 1), (25, 1), 2, None).unwrap();
        assert_eq!(tail.frames, 3);
        let ticks: u64 = (0..3).map(|i| u64::from(tail.duration(i).unwrap())).sum();
        assert!((ticks as f64 / tail.timescale as f64 - 0.08).abs() < 1e-8);
    }

    #[test]
    fn an_instant_one_nanosecond_before_a_cut_stays_on_the_outgoing_side() {
        let pts = [0, 100_000_001, 200_000_000];
        let t = Timeline::new(Rate::Fixed(10, 1), (10, 1), 2, Some(&pts)).unwrap();
        assert_eq!(t.start(1), 100_000_000);
        let (left, phase) = t.sample(1);
        assert_eq!(left, 0);
        assert!(phase < 1.);
    }

    #[test]
    fn variable_presentation_keeps_each_boundary() {
        let pts = [0, 10_000_000, 40_000_000, 120_000_000];
        let t = Timeline::new(Rate::Double, (25, 1), 3, Some(&pts)).unwrap();
        assert_eq!((t.start(3), t.sample(3)), (25_000_000, (1, 0.5)));
        assert_eq!(t.start(5), 80_000_000);
        assert!(Timeline::new(Rate::Source, (25, 1), 2, Some(&[0, 0, 1])).is_err());
        assert_eq!(Rate::parse("59.940").unwrap(), Rate::Fixed(2997, 50));
        for bad in ["0", "-2", "0/1", "1/0", "bogus", "NaN", "1.2.3"] {
            assert!(Rate::parse(bad).is_err());
        }
    }
}
