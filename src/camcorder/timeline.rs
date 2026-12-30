use super::{
    recognition::Line,
    stamp::{self, Date},
    Options,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Position {
    pub frame: usize,
    pub ticks: u64,
}

#[derive(Debug)]
pub(super) struct Span<T> {
    pub start: Position,
    pub end: u64,
    pub value: T,
    pub hits: usize,
    total: usize,
}

impl<T> Span<T> {
    pub fn confidence(&self) -> usize {
        self.total / self.hits
    }
    fn map<U>(self, value: U) -> Span<U> {
        Span {
            start: self.start,
            end: self.end,
            hits: self.hits,
            total: self.total,
            value,
        }
    }
}

/// Each track has its own evidence. A ticking seconds field must not break
/// an otherwise steady date. A dropout can bridge a short interruption, but
/// an established new reading ends the previous run at its first sample.
#[derive(Debug)]
struct Track<T> {
    spans: Vec<Span<T>>,
    last_sample: usize,
    pending: Vec<(usize, Span<T>)>,
}
impl<T> Default for Track<T> {
    fn default() -> Self {
        Self {
            spans: Vec::new(),
            last_sample: 0,
            pending: Vec::new(),
        }
    }
}
impl<T: PartialEq> Track<T> {
    fn observe(&mut self, at: Position, end: u64, item: Option<(T, usize)>, options: &Options) {
        let index = at.frame / options.step;
        self.pending
            .retain(|(last, _)| index - last <= options.gap.saturating_add(1));
        let Some((value, score)) = item else { return };
        if let Some(last) = self.spans.last_mut() {
            if last.value == value && index - self.last_sample <= options.gap.saturating_add(1) {
                self.last_sample = index;
                self.pending.clear();
                last.hits += 1;
                last.total += score;
                last.end = end;
                return;
            }
        }
        let mut run = match self.pending.iter().position(|(_, p)| p.value == value) {
            Some(i) => self.pending.swap_remove(i).1,
            None => Span {
                start: at,
                end,
                value,
                hits: 0,
                total: 0,
            },
        };
        run.hits += 1;
        run.total += score;
        run.end = end;
        if run.hits >= options.hits {
            self.pending.clear();
            self.last_sample = index;
            self.spans.push(run);
        } else {
            self.pending.push((index, run));
        }
    }
}

#[derive(Default)]
pub(super) struct Timeline {
    dates: Track<Date>,
    clocks: Track<String>,
    titles: Track<String>,
}

pub(super) struct Report {
    pub dates: Vec<Span<String>>,
    pub clocks: Vec<Span<String>>,
    pub titles: Vec<Span<String>>,
    pub chapters: BTreeMap<u64, String>,
    pub date_order: String,
    pub estimated: bool,
}

fn strongest<T: PartialEq>(candidates: &mut Option<(T, usize)>, item: Option<T>, score: usize) {
    if let Some(value) = item {
        if candidates.as_ref().is_none_or(|(_, c)| score > *c) {
            *candidates = Some((value, score));
        }
    }
}

impl Timeline {
    pub fn push(&mut self, at: Position, end: u64, lines: Vec<Line>, options: &Options) {
        let (mut date, mut time) = (None, None);
        let mut words = Vec::new();
        let mut score = 0;
        for line in lines {
            let (d, t) = stamp::parse(&line.text, &options.order, options.year_start);
            if d.is_some() || t.is_some() {
                if line.timestamp {
                    strongest(&mut date, d, line.confidence);
                    strongest(&mut time, t, line.confidence);
                }
                continue;
            }
            if line.title {
                let letters = line.text.bytes().filter(u8::is_ascii_alphabetic).count();
                let digits = line.text.bytes().filter(u8::is_ascii_digit).count();
                if letters >= options.letters
                    && !(digits >= 3 && line.text.contains(['/', ':', '.', '-']))
                {
                    score += line.confidence;
                    words.push(line.text);
                }
            }
        }
        let title = (!words.is_empty()).then(|| (words.join(" "), score / words.len()));
        self.dates.observe(at, end, date, options);
        self.clocks.observe(at, end, time, options);
        self.titles.observe(at, end, title, options);
    }

    pub fn finish(self, options: &Options, fps: (u32, u32)) -> Report {
        let mut evidence = [0usize; 2];
        let mut ambiguous = false;
        for d in &self.dates.spans {
            match d.value {
                Date::Evidence { day_first, .. } => evidence[day_first as usize] += d.hits,
                Date::Ambiguous { .. } => ambiguous = true,
                _ => (),
            }
        }
        // Resolve ambiguous stamps for the entire tape, including those
        // preceding the first unambiguous reading. Disclose a timing fallback.
        let day_first = if evidence[0] == evidence[1] {
            u64::from(fps.0) == 25 * u64::from(fps.1) || u64::from(fps.0) == 50 * u64::from(fps.1)
        } else {
            evidence[1] > evidence[0]
        };
        let date_order = if options.order == "auto" {
            if day_first {
                "dmy"
            } else {
                "mdy"
            }
        } else {
            &options.order
        }
        .to_owned();
        let dates = self
            .dates
            .spans
            .into_iter()
            .map(|d| {
                let value = d.value.formatted(day_first);
                d.map(value)
            })
            .collect::<Vec<_>>();
        let mut chapters = BTreeMap::new();
        if matches!(options.chapters.as_str(), "both" | "titles") {
            for title in &self.titles.spans {
                chapters.insert(title.start.ticks, title.value.clone());
            }
        }
        if matches!(options.chapters.as_str(), "both" | "dates") {
            let mut prior = None;
            for d in &dates {
                if prior != Some(&d.value) {
                    chapters
                        .entry(d.start.ticks)
                        .and_modify(|s| s.push_str(&format!(" · {}", d.value)))
                        .or_insert_with(|| d.value.clone());
                    prior = Some(&d.value);
                }
            }
        }
        Report {
            dates,
            clocks: self.clocks.spans,
            titles: self.titles.spans,
            chapters,
            date_order,
            estimated: ambiguous && evidence[0] == evidence[1],
        }
    }
}

impl Report {
    pub fn time_at(&self, ticks: u64) -> Option<&str> {
        let i = self.clocks.partition_point(|c| c.start.ticks <= ticks);
        i.checked_sub(1)
            .and_then(|n| self.clocks.get(n))
            .filter(|c| ticks < c.end)
            .map(|c| c.value.as_str())
    }

    pub fn recording_dates(&self) -> Vec<String> {
        let mut result = Vec::new();
        for date in &self.dates {
            if !result.contains(&date.value) {
                result.push(date.value.clone());
            }
        }
        result
    }
}
