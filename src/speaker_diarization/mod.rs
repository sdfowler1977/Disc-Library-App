//! Anonymous speaker turns on the original sample clock.
//!
//! A voiced activity detector finds islands of speech. Overlapping windows
//! pool pitch and cepstral statistics. Distance-based clustering estimates
//! the roster, then a minimum-cost path refines the turns in each island.
//! No voiceprints are stored across recordings.
mod acoustics;
mod clustering;
use crate::spoken_language::dsp;
use acoustics::{Frame, HOP_MS};
use std::ops::Range;

#[derive(Debug, Clone)]
pub struct Config {
    /// Higher values include quieter and less periodic speech.
    pub sensitivity: f64,
    pub threshold_db: f64,
    pub min_speech_ms: usize,
    pub gap_ms: usize,
    pub window_ms: usize,
    pub cluster_threshold: f64,
    pub switch_penalty: f64,
    /// Zero estimates the number from the audio.
    pub speaker_count: usize,
    /// Zero uses available parallelism.
    pub workers: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            sensitivity: 0.5,
            threshold_db: -58.0,
            min_speech_ms: 180,
            gap_ms: 260,
            window_ms: 1500,
            cluster_threshold: 1.0,
            switch_penalty: 0.45,
            speaker_count: 0,
            workers: 0,
        }
    }
}

impl Config {
    pub fn worker_slots(&self) -> usize {
        if self.workers == 0 {
            crate::memory_budget::host_cpu_cores()
        } else {
            self.workers
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if !(0.0..=1.0).contains(&self.sensitivity) {
            return Err("sensitivity must be between 0 and 1".into());
        }
        if !self.threshold_db.is_finite() || self.threshold_db > 0.0 {
            return Err("threshold_db must be finite and at or below 0 dBFS".into());
        }
        if self.min_speech_ms == 0 || self.window_ms == 0 {
            return Err("min_speech_ms and window_ms must be positive".into());
        }
        if !self.cluster_threshold.is_finite() || self.cluster_threshold <= 0.0 {
            return Err("cluster_threshold must be positive".into());
        }
        if !self.switch_penalty.is_finite() || self.switch_penalty < 0.0 {
            return Err("switch_penalty must be nonnegative".into());
        }
        Ok(())
    }
}

/// Parse the same one-based, comma-separated selection in settings and requests.
pub fn selection(text: &str) -> Result<Vec<usize>, String> {
    if text.trim() == "all" {
        return Ok(Vec::new());
    }
    let mut ids = Vec::new();
    for item in text.split(',') {
        let id = item
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|&i| i != 0)
            .ok_or("speakers must be all or a comma-separated list of positive speaker numbers")?;
        ids.push(id);
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// The end frame is exclusive. Speakers are numbered from one by first use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Turn {
    /// Primary speaker retained for single-speaker consumers.
    pub speaker: usize,
    /// Every speaker active during this span, including `speaker`.
    pub speakers: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug)]
pub struct ExecutionMeasure {
    pub vector_backend: String,
    pub distance_kernels: usize,
    pub vector_kernels: usize,
    pub scalar_kernels: usize,
}

impl Default for ExecutionMeasure {
    fn default() -> Self {
        Self {
            vector_backend: "not_used".into(),
            distance_kernels: 0,
            vector_kernels: 0,
            scalar_kernels: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Analysis {
    pub turns: Vec<Turn>,
    pub speakers: usize,
    pub workers_used: usize,
    pub activity_db: f64,
    pub execution: ExecutionMeasure,
}

type Stop<'a> = &'a (dyn Fn() -> bool + Sync);
fn check(cancel: Stop<'_>) -> Result<(), String> {
    if cancel() {
        Err("Speaker diarization cancelled".into())
    } else {
        Ok(())
    }
}

fn activity(frames: &[Frame], config: &Config) -> (f64, Vec<Range<usize>>) {
    let levels: Vec<_> = frames.iter().map(|x| x.level).collect();
    let noise = dsp::percentile(&levels, 0.10);
    let loud = dsp::percentile(&levels, 0.95);
    // Limit the adaptive noise estimate on continuous speech, and the
    // dynamic range when the floor is digital silence.
    let floor = (noise + 10.0 - 8.0 * config.sensitivity)
        .min(loud - 8.0)
        .max(loud - 20.0 - 32.0 * config.sensitivity)
        .max(config.threshold_db);
    let min = config.min_speech_ms.div_ceil(HOP_MS);
    let mut spans = Vec::new();
    let mut i = 0;
    while i < frames.len() {
        if frames[i].level < floor {
            i += 1;
            continue;
        }
        let start = i;
        let mut end = i;
        let mut active = 0;
        let mut voiced = 0;
        while i < frames.len() {
            let f = &frames[i];
            if f.level >= floor {
                end = i + 1;
                active += 1;
                if is_voiced(f, config) {
                    voiced += 1;
                }
            } else if i - end >= config.gap_ms / HOP_MS {
                break;
            }
            i += 1;
        }
        // Consonants and breaths may extend a voiced nucleus. Reject
        // stationary narrow-band tones, brief impulses and unvoiced noise.
        if end - start >= min && voiced as f64 >= active as f64 * (0.25 - 0.20 * config.sensitivity)
        {
            let pitches: Vec<_> = frames[start..end]
                .iter()
                .filter(|f| f.level >= floor && is_voiced(f, config))
                .map(|f| f.pitch)
                .collect();
            let variation = dsp::percentile(&pitches, 0.90) - dsp::percentile(&pitches, 0.10);
            let energy = &levels[start..end];
            if variation < 0.25 && dsp::percentile(energy, 0.9) - dsp::percentile(energy, 0.1) < 3.0
            {
                continue;
            }
            spans.push(start..end);
        }
    }
    (floor, spans)
}

fn is_voiced(frame: &Frame, config: &Config) -> bool {
    frame.periodicity >= 0.65 - 0.45 * config.sensitivity && frame.concentration < 0.985
}

/// Analyze one interleaved soundtrack. The caller retains the original media.
pub fn analyze(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    config: &Config,
    cancel: Stop<'_>,
) -> Result<Analysis, String> {
    analyze_with_vector(samples, channels, sample_rate, config, true, cancel)
}

/// Analyze with the runtime-dispatched CPU vector path enabled or disabled.
pub fn analyze_with_vector(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    config: &Config,
    allow_vector: bool,
    cancel: Stop<'_>,
) -> Result<Analysis, String> {
    check(cancel)?;
    config.validate()?;
    if channels == 0
        || sample_rate == 0
        || samples.is_empty()
        || samples.len() % channels != 0
        || samples.iter().any(|x| !x.is_finite())
    {
        return Err("Expected complete, finite audio frames and a nonzero sample rate".into());
    }
    let (frames, workers_used, _features) =
        acoustics::frames(samples, channels, sample_rate, config, cancel)?;
    check(cancel)?;
    let (activity_db, spans) = activity(&frames, config);
    let mut execution = ExecutionMeasure::default();
    let mut turns = clustering::turns(
        &frames,
        &spans,
        activity_db,
        config,
        allow_vector,
        &mut execution,
        cancel,
    )?;
    let clock = |index: usize| -> usize {
        ((index as u128 * HOP_MS as u128 * sample_rate as u128 / 1000)
            .min((samples.len() / channels) as u128)) as usize
    };
    for turn in &mut turns {
        turn.start = clock(turn.start);
        turn.end = clock(turn.end);
    }
    check(cancel)?;
    let speakers = turns
        .iter()
        .flat_map(|turn| turn.speakers.iter().copied())
        .max()
        .unwrap_or_default();
    Ok(Analysis {
        speakers,
        turns,
        workers_used,
        activity_db,
        execution,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_codecs::mpeg_audio::decode_mpeg_audio;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn recording(name: &str) -> Vec<f32> {
        let bytes = std::fs::read(format!("tests/fixtures/spoken_language/{name}.mp3")).unwrap();
        let track = decode_mpeg_audio(&bytes).unwrap();
        assert_eq!((track.sample_rate, track.channels), (16_000, 1));
        track.samples
    }

    #[test]
    fn both_readers_return_across_different_utterances() {
        let a = recording("english_speech");
        let b = recording("english_speech_alt");
        let mut dialogue = Vec::new();
        let rate = 16_000;
        for start in [1, 7] {
            for clip in [&a, &b] {
                dialogue.extend_from_slice(&clip[start * rate..(start + 4) * rate]);
                dialogue.resize(dialogue.len() + rate, 0.0);
            }
        }
        let result = analyze(&dialogue, 1, 16000, &Config::default(), &|| false).unwrap();
        let scalar =
            analyze_with_vector(&dialogue, 1, 16000, &Config::default(), false, &|| false).unwrap();
        assert_eq!(result.turns, scalar.turns);
        assert_eq!(
            scalar.execution.scalar_kernels,
            scalar.execution.distance_kernels
        );
        assert_eq!(
            result.execution.vector_kernels + result.execution.scalar_kernels,
            result.execution.distance_kernels
        );
        assert_eq!(result.speakers, 2, "{:?}", result.turns);
        assert_eq!(
            result.workers_used,
            crate::memory_budget::host_cpu_cores().min(2000)
        );
        for (sec, who) in [(2, 1), (7, 2), (12, 1), (15, 2)] {
            let t = sec * rate + rate / 2;
            assert!(
                result
                    .turns
                    .iter()
                    .any(|s| s.start <= t && t < s.end && s.speaker == who),
                "{:?}",
                result.turns
            );
        }
        let forced = Config {
            workers: 1,
            speaker_count: 2,
            ..Config::default()
        };
        let again = analyze(&dialogue, 1, 16000, &forced, &|| false).unwrap();
        assert_eq!(again.workers_used, 1);
        assert_eq!(result.turns, again.turns);
    }

    #[test]
    fn continuous_dialogue_can_change_speakers_without_silence_boundaries() {
        let a = recording("english_speech");
        let b = recording("english_speech_alt");
        let mut samples = Vec::new();
        for start in [1, 7] {
            for clip in [&a, &b] {
                samples.extend_from_slice(&clip[start * 16000..(start + 4) * 16000]);
            }
        }
        let config = Config {
            gap_ms: 16_000,
            ..Config::default()
        };
        let result = analyze(&samples, 1, 16000, &config, &|| false).unwrap();
        assert!(result
            .turns
            .windows(2)
            .all(|pair| pair[0].end == pair[1].start));
        assert!(
            result.turns.iter().all(|turn| turn.speakers.len() == 1),
            "{:?}",
            result.turns
        );
        for (seconds, expected) in [(2, 1), (6, 2), (10, 1), (14, 2)] {
            let middle = seconds * 16000;
            assert!(
                result.turns.iter().any(|turn| {
                    (turn.start..turn.end).contains(&middle) && turn.speaker == expected
                }),
                "{expected} at {seconds}s: {:?}",
                result.turns
            );
        }
    }

    #[test]
    fn simultaneous_recorded_readers_are_listed_on_the_same_turn() {
        let a = recording("english_speech");
        let b = recording("english_speech_alt");
        let mut stereo = Vec::new();
        for &sample in &a[16000..5 * 16000] {
            stereo.extend_from_slice(&[sample, 0.0]);
        }
        for (&left, &right) in a[5 * 16000..9 * 16000].iter().zip(&b[16000..5 * 16000]) {
            stereo.extend_from_slice(&[left * 0.5, right * 0.5]);
        }
        for &sample in &b[5 * 16000..9 * 16000] {
            stereo.extend_from_slice(&[0.0, sample]);
        }
        let result = analyze(
            &stereo,
            2,
            16000,
            &Config {
                workers: 1,
                speaker_count: 2,
                ..Config::default()
            },
            &|| false,
        )
        .unwrap();
        assert_eq!(result.speakers, 2, "{:?}", result.turns);
        let overlap = 5 * 16000;
        assert!(
            result.turns.iter().any(|turn| {
                turn.start <= overlap && overlap < turn.end && turn.speakers.len() > 1
            }),
            "{:?}",
            result.turns
        );
    }

    #[test]
    fn local_memory_budget_and_subsample_tail() {
        use crate::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};
        let mut budget = BudgetConfig::new(ResourceMode::Standard);
        budget.ceiling = Ceiling::Bytes(1);
        let small = enter_local_config(budget);
        let config = Config {
            workers: 1,
            ..Config::default()
        };
        assert!(analyze(&[0.; 16000], 1, 16000, &config, &|| false).is_err());
        drop(small);
        let _unbounded = enter_local_config(BudgetConfig::new(ResourceMode::Yolo));
        let tail = analyze(&[0.1], 1, 192000, &config, &|| false).unwrap();
        assert!(tail.turns.is_empty());
        assert!(tail.activity_db.is_finite());
    }

    #[test]
    fn pauses_do_not_imply_a_new_reader() {
        let audio = recording("english_speech");
        let result = analyze(&audio, 1, 16000, &Config::default(), &|| false).unwrap();
        assert!(result.turns.len() > 1);
        assert_eq!(result.speakers, 1);
    }

    #[test]
    fn silence_stationary_music_and_invalid_audio() {
        for audio in [vec![0.; 16000], recording("instrumental_audio")] {
            assert!(analyze(&audio, 1, 16000, &Config::default(), &|| false)
                .unwrap()
                .turns
                .is_empty());
        }
        for input in [vec![], vec![f32::NAN; 2], vec![0.; 3]] {
            assert!(analyze(&input, 2, 16000, &Config::default(), &|| false).is_err());
        }
    }

    #[test]
    fn selection_sensitivity_and_worker_partition() {
        assert_eq!(selection("3, 1, 3").unwrap(), vec![1, 3]);
        for invalid in ["", "0", "1,-2", "1,", "all,3"] {
            assert!(selection(invalid).is_err());
        }
        let audio: Vec<_> = (0..44100 * 3)
            .flat_map(|i| {
                let phase = i as f64 * std::f64::consts::TAU * 150.0 / 44100.0;
                let x = ((phase.sin() + 0.5 * (phase * 3.).sin())
                    * (1.0 + 0.5 * (phase / 25.).sin())) as f32;
                let gain = match i / 44100 {
                    0 => 0.25,
                    1 => 0.0,
                    _ => 0.0025,
                };
                [x * gain, -x * gain]
            })
            .collect();
        let run = |sensitivity, workers| {
            analyze(
                &audio,
                2,
                44100,
                &Config {
                    sensitivity,
                    workers,
                    ..Config::default()
                },
                &|| false,
            )
            .unwrap()
        };
        let quiet = run(1.0, 1);
        assert_eq!(quiet.turns.len(), 2);
        assert_eq!(run(0., 3).turns.len(), 1);
        let other = run(1., 7);
        assert_eq!(other.workers_used, 7);
        assert_eq!(quiet.turns, other.turns);
        assert_eq!(
            Config {
                workers: usize::MAX,
                ..Config::default()
            }
            .worker_slots(),
            usize::MAX
        );
        let polls = AtomicUsize::new(0);
        assert!(analyze(&audio, 2, 44100, &Config::default(), &|| polls
            .fetch_add(1, Ordering::Relaxed)
            > 5)
        .unwrap_err()
        .contains("cancelled"));
    }
}
