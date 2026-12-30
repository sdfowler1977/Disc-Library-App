//! Word postings are per title. Sequence joins never cross a source boundary.
use super::{check, Event, Hit, Options, R};
use std::{collections::HashMap, sync::atomic::AtomicBool};

#[derive(Debug)]
struct Clause {
    channel: String,
    words: Vec<String>,
    phrase: bool,
}

#[derive(Debug)]
pub(super) struct Query(Vec<Vec<Clause>>);

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

// Apply visual synonyms only to the visual channel: spoken and displayed
// words (including articles and colour names) must keep their literal meaning.
fn concept(word: &str) -> &str {
    match word {
        "a" | "an" | "the" | "of" | "with" | "in" | "on" | "is" | "at" | "to" | "shows"
        | "showing" | "and" | "very" | "from" | "towards" | "across" => "",
        "shot" | "frame" | "picture" | "screen" | "background" | "view" => "scene",
        "colourful" | "saturated" | "vivid" => "colorful",
        "dim" | "shadowy" => "dark",
        "light" | "sunny" => "bright",
        "monochrome" | "greyscale" | "grayscale" => "monochrome",
        "grey" => "gray",
        "scarlet" | "crimson" => "red",
        "golden" | "gold" => "yellow",
        "violet" => "purple",
        "ocean" | "sea" | "lake" => "water",
        "grass" | "trees" | "forest" | "greenery" => "vegetation",
        "outside" | "outdoors" => "outdoor",
        "circular" | "round" | "ball" => "circle",
        "box" | "rectangular" => "rectangle",
        "moves" | "moving" | "movement" | "action" => "motion",
        "rightward" | "rightwards" => "right",
        "leftward" | "leftwards" => "left",
        "upward" | "upwards" => "up",
        "downward" | "downwards" => "down",
        "stationary" | "static" | "frozen" => "still",
        "cuts" | "transition" | "change" => "cut",
        _ => word,
    }
}

fn clause(text: &str) -> R<Clause> {
    let (channel, body) = match text.trim().split_once(':') {
        Some((key, body)) if !key.contains('"') => (
            match key.trim() {
                "scene" | "visual" => "visual",
                "ocr" | "text" => "ocr",
                "speech" | "spoken" | "voice" => "speech",
                _ => return Err(format!("Unknown moment channel {key}")),
            },
            body.trim(),
        ),
        _ => ("", text.trim()),
    };
    let phrase = body.starts_with('"') && body.ends_with('"');
    let words = words(body);
    if words.is_empty() || body.contains('"') && (!phrase || body.matches('"').count() != 2) {
        return Err("Each query step needs words or a quoted phrase".into());
    }
    Ok(Clause {
        channel: channel.into(),
        words,
        phrase,
    })
}

impl Query {
    pub(super) fn parse(input: &str) -> R<Self> {
        let text = format!(
            " {} ",
            input
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_lowercase()
        );
        let mut steps = Vec::new();
        let mut alternatives = Vec::new();
        let mut quoted = false;
        let mut start = 0;
        let mut i = 0;
        while i < text.len() {
            let tail = &text[i..];
            if tail.starts_with('"') {
                quoted = !quoted;
            }
            let delimiter = [" followed by ", " then ", "->", "→", "|"]
                .into_iter()
                .find(|sep| !quoted && tail.starts_with(sep));
            if let Some(separator) = delimiter {
                alternatives.push(clause(&text[start..i])?);
                if separator != "|" {
                    steps.push(std::mem::take(&mut alternatives));
                }
                i += separator.len();
                start = i;
            } else {
                i += tail.chars().next().unwrap().len_utf8();
            }
        }
        alternatives.push(clause(&text[start..])?);
        steps.push(alternatives);
        Ok(Self(steps))
    }

    pub(super) fn search(
        &self,
        path: &str,
        duration: u64,
        events: &[Event],
        opts: &Options,
        cancel: &AtomicBool,
    ) -> R<Vec<Hit>> {
        let mut postings: HashMap<String, Vec<usize>> = HashMap::new();
        let mut tokens = Vec::new();
        for (i, event) in events.iter().enumerate() {
            check(cancel)?;
            let terms = words(&event.text);
            if opts.accepts(event)
                && event.end > opts.start
                && (opts.end == 0 || event.start < opts.end)
            {
                for word in &terms {
                    let indices = postings.entry(word.clone()).or_default();
                    if indices.last() != Some(&i) {
                        indices.push(i);
                    }
                }
            }
            tokens.push(terms);
        }
        // Work backwards. Keep the best complete suffix for each anchor, so a
        // locally good match can never hide a later viable step of a sequence.
        let mut suffix: Vec<Hit> = Vec::new();
        for (depth, alternatives) in self.0.iter().rev().enumerate() {
            let mut candidates = std::collections::BTreeMap::<usize, f64>::new();
            for c in alternatives {
                for channel in ["visual", "ocr", "speech"] {
                    if !c.channel.is_empty() && c.channel != channel {
                        continue;
                    }
                    let terms: Vec<_> = c
                        .words
                        .iter()
                        .map(|word| {
                            if channel == "visual" && !c.phrase {
                                concept(word)
                            } else {
                                word.as_str()
                            }
                        })
                        .filter(|w| !w.is_empty())
                        .collect();
                    let Some(indices) = terms
                        .iter()
                        .map(|word| postings.get(*word).map_or(&[][..], Vec::as_slice))
                        .min_by_key(|entries| entries.len())
                    else {
                        continue;
                    };
                    for &i in indices {
                        let event = &events[i];
                        if channel != event.channel {
                            continue;
                        }
                        let haystack = &tokens[i];
                        let contiguous = haystack.windows(terms.len()).any(|slice| slice == terms);
                        if !contiguous
                            && (c.phrase
                                || !terms.iter().all(|word| haystack.iter().any(|s| s == word)))
                        {
                            continue;
                        }
                        let ratio = terms.len() as f64 / haystack.len() as f64;
                        let score = event.confidence
                            * (0.65 + 0.2 * f64::from(contiguous) + 0.15 * ratio.min(1.));
                        let value = candidates.entry(i).or_default();
                        *value = value.max(score);
                    }
                }
            }
            let mut next = Vec::new();
            // Sliding maximum over the valid time interval in the next step.
            // A range tree also handles overlapping captions with non-monotone ends.
            let best = RangeBest::new(&suffix);
            for (i, score) in candidates {
                check(cancel)?;
                let mut event = events[i].clone();
                event.start = event.start.max(opts.start);
                if opts.end != 0 {
                    event.end = event.end.min(opts.end);
                }
                let mut hit = Hit {
                    path: path.to_owned(),
                    duration,
                    start: event.start,
                    end: event.end,
                    score,
                    events: vec![event],
                };
                if depth != 0 {
                    let left = suffix.partition_point(|s| s.start <= hit.start);
                    let right = if opts.gap == 0 {
                        suffix.len()
                    } else {
                        suffix.partition_point(|s| s.start <= hit.end.saturating_add(opts.gap))
                    };
                    let Some(tail) = best.get(left, right) else {
                        continue;
                    };
                    hit.end = hit.end.max(tail.end);
                    hit.score += tail.score;
                    hit.events.extend_from_slice(&tail.events);
                }
                next.push(hit);
            }
            if next.is_empty() {
                return Ok(next);
            }
            suffix = next;
        }
        for hit in &mut suffix {
            hit.score /= self.0.len() as f64;
        }
        Ok(suffix)
    }
}

struct RangeBest<'a>(Vec<Option<&'a Hit>>);

fn better<'a>(a: Option<&'a Hit>, b: Option<&'a Hit>) -> Option<&'a Hit> {
    match (a, b) {
        (Some(x), Some(y)) if x.score > y.score || (x.score == y.score && x.start <= y.start) => a,
        _ => b.or(a),
    }
}

impl<'a> RangeBest<'a> {
    fn new(items: &'a [Hit]) -> Self {
        let n = items.len();
        let mut tree = vec![None; n];
        tree.extend(items.iter().map(Some));
        for i in (1..n).rev() {
            tree[i] = better(tree[i * 2], tree[i * 2 + 1]);
        }
        Self(tree)
    }
    fn get(&self, start: usize, end: usize) -> Option<&'a Hit> {
        let n = self.0.len() / 2;
        let (mut l, mut r) = (start + n, end + n);
        let mut result = None;
        while l < r {
            if l % 2 == 1 {
                result = better(result, self.0[l]);
                l += 1;
            }
            if r % 2 == 1 {
                r -= 1;
                result = better(result, self.0[r]);
            }
            l /= 2;
            r /= 2;
        }
        result
    }
}
