//! Checks for the content matching engine.
//!
//! The engine is measured against synthetic recordings: clean sources, a
//! simulated VHS capture (channel blur, tape hiss, level shift) and a
//! simulated re-encode (bandwidth loss, quantization, level shift) of the
//! same content, plus unrelated titles that must never group. The checks
//! prove precision and recall on matching pairs, zero false groupings on
//! unrelated titles, series grouping by opening audio and chapter hints,
//! stored-record round trips with their format markers, determinism, and the
//! pins that keep the picture hash and the peak picker honest.
//!
//! The module is included by path so it is tested standalone, exactly as it
//! ships, without the product's module tree.

#[path = "../src/content_match.rs"]
mod content_match;

use content_match::{
    build_recording, chapter_hint_similarity, copy_grouping, same_recording, scene_hash,
    series_grouping, spectral_peaks, Frame, HintKind, MatchSettings, Recording, Sound,
    StoredRecord, SCENE_HASH_FORMAT, SPECTRAL_PEAK_FORMAT,
};
use std::collections::BTreeSet;

// ---------------------------------------------------------------------------
// The synthetic library
// ---------------------------------------------------------------------------

const WIDTH: u32 = 64;
const HEIGHT: u32 = 48;
const RATE: u32 = 8000;
const SCENE_COUNT: usize = 5;
const CARD_FRAMES: u32 = 32;
const SCENE_FRAMES: u32 = 24;
const AUDIO_SAMPLES: usize = 56000;
const THEME_END: usize = 28000;
const GAP_SAMPLES: usize = 6000;

/// A deterministic noise source. Every recording in these checks is built
/// from a fixed seed, so a failure names itself instead of drifting.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03 | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x.wrapping_mul(0x2545F4914F6CDD1D);
        self.0
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / ((1u64 << 53) - 1) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.unit() * (hi - lo)
    }
}

/// One scene: a base level, a travelling ripple and a coarse block field.
struct Scene {
    base: f64,
    amp: f64,
    fx: f64,
    fy: f64,
    phase: f64,
    speed: f64,
    block: u32,
    contrast: f64,
}

fn scenes_for(rng: &mut Rng) -> Vec<Scene> {
    let mut out = Vec::new();
    let mut base = rng.range(95.0, 150.0);
    for i in 0..SCENE_COUNT {
        if i > 0 {
            // Step the base well away from the previous scene, so every
            // boundary reads as a cut in every copy.
            let step = if base > 122.5 { -1.0 } else { 1.0 };
            base = (base + step * rng.range(52.0, 68.0)).clamp(82.0, 168.0);
        }
        out.push(Scene {
            base,
            amp: rng.range(24.0, 44.0),
            fx: rng.range(0.06, 0.18),
            fy: rng.range(0.06, 0.18),
            phase: rng.range(0.0, std::f64::consts::TAU),
            speed: rng.range(0.012, 0.028),
            block: 6 + (rng.next() % 4) as u32,
            contrast: rng.range(10.0, 18.0),
        });
    }
    out
}

fn scene_pixel(scene: &Scene, x: u32, y: u32, frame: u32) -> u8 {
    let wave = (f64::from(x) * scene.fx
        + f64::from(y) * scene.fy
        + f64::from(frame) * scene.speed
        + scene.phase)
        * std::f64::consts::TAU;
    let ripple = scene.amp * wave.sin();
    let bx = i64::from(x / scene.block);
    let by = i64::from(y / scene.block);
    let block = if (bx + by).rem_euclid(2) == 0 {
        scene.contrast
    } else {
        -scene.contrast
    };
    (scene.base + ripple + block).clamp(0.0, 255.0).round() as u8
}

/// A title card: a bright field and a few bars on black.
struct Card {
    rect: [u32; 4],
    lines: Vec<[u32; 4]>,
}

fn card_for(rng: &mut Rng) -> Card {
    let x0 = rng.range(10.0, 22.0) as u32;
    let y0 = rng.range(10.0, 18.0) as u32;
    let x1 = (x0 + rng.range(18.0, 30.0) as u32).min(WIDTH - 4);
    let y1 = (y0 + rng.range(10.0, 16.0) as u32).min(HEIGHT - 10);
    let mut lines = Vec::new();
    let count = 2 + (rng.next() % 2) as usize;
    for i in 0..count {
        let ly = (y1 + 4 + i as u32 * 4).min(HEIGHT - 3);
        let lx0 = (x0 + rng.range(0.0, 6.0) as u32).min(WIDTH - 8);
        let lx1 = (lx0 + rng.range(14.0, 26.0) as u32).min(WIDTH - 2);
        lines.push([lx0, ly, lx1, ly + 2]);
    }
    Card {
        rect: [x0, y0, x1, y1],
        lines,
    }
}

fn card_pixel(card: &Card, x: u32, y: u32) -> u8 {
    if x >= card.rect[0] && x < card.rect[2] && y >= card.rect[1] && y < card.rect[3] {
        return 232;
    }
    for line in &card.lines {
        if x >= line[0] && x < line[2] && y >= line[1] && y < line[3] {
            return 224;
        }
    }
    8
}

fn title_frames(scenes: &[Scene], card: &Card) -> Vec<Frame> {
    let mut frames = Vec::new();
    for _ in 0..CARD_FRAMES {
        let luma = (0..WIDTH * HEIGHT)
            .map(|i| card_pixel(card, i % WIDTH, i / WIDTH))
            .collect();
        frames.push(Frame {
            luma,
            width: WIDTH,
            height: HEIGHT,
        });
    }
    for scene in scenes {
        for f in 0..SCENE_FRAMES {
            let luma = (0..WIDTH * HEIGHT)
                .map(|i| scene_pixel(scene, i % WIDTH, i / WIDTH, f))
                .collect();
            frames.push(Frame {
                luma,
                width: WIDTH,
                height: HEIGHT,
            });
        }
    }
    frames
}

/// One tone section with a raised-cosine edge, so no section boundary reads
/// as silence.
fn tone_section(samples: &mut [f32], from: usize, to: usize, freqs: [f64; 3], phases: [f64; 3]) {
    let span = to - from;
    if span == 0 {
        return;
    }
    let edge = 200usize.min(span / 2);
    for i in from..to {
        let t = i as f64 / f64::from(RATE);
        let front = ((i - from) as f64 / edge as f64).min(1.0);
        let back = ((to - i) as f64 / edge as f64).min(1.0);
        let envelope = (0.5 - 0.5 * (std::f64::consts::PI * front).cos())
            .min(0.5 - 0.5 * (std::f64::consts::PI * back).cos());
        let mut value = 0.0;
        for k in 0..3 {
            value += 0.24 * (std::f64::consts::TAU * freqs[k] * t + phases[k]).sin();
        }
        samples[i] = (value * envelope) as f32;
    }
}

/// One recording's sound: an opening theme, episode content, a silent gap
/// and a short tail. The gap is the chapter hint the series layout shares.
fn build_sound(rng: &mut Rng, theme: [f64; 3], content: [f64; 3], gap_at: f64) -> Sound {
    let mut samples = vec![0f32; AUDIO_SAMPLES];
    let gap_start = ((AUDIO_SAMPLES as f64) * gap_at) as usize;
    let gap_end = (gap_start + GAP_SAMPLES).min(AUDIO_SAMPLES);
    let mut phases = || {
        [
            rng.range(0.0, std::f64::consts::TAU),
            rng.range(0.0, std::f64::consts::TAU),
            rng.range(0.0, std::f64::consts::TAU),
        ]
    };
    tone_section(&mut samples, 0, THEME_END, theme, phases());
    tone_section(&mut samples, THEME_END, gap_start, content, phases());
    tone_section(&mut samples, gap_end, AUDIO_SAMPLES, content, phases());
    Sound {
        samples,
        sample_rate: RATE,
    }
}

struct TitleData {
    frames: Vec<Frame>,
    sound: Sound,
}

fn title_data(seed: u64, theme: [f64; 3], content: [f64; 3], gap_at: f64) -> TitleData {
    let mut rng = Rng::new(seed);
    let scenes = scenes_for(&mut rng);
    let card = card_for(&mut rng);
    let frames = title_frames(&scenes, &card);
    let sound = build_sound(&mut rng, theme, content, gap_at);
    TitleData { frames, sound }
}

/// The simulated VHS capture: channel blur, tape hiss and a level shift.
fn vhs_frames(frames: &[Frame], rng: &mut Rng) -> Vec<Frame> {
    frames
        .iter()
        .map(|frame| {
            let w = frame.width as usize;
            let h = frame.height as usize;
            let mut horizontal = vec![0u8; frame.luma.len()];
            let mut vertical = vec![0u8; frame.luma.len()];
            for y in 0..h {
                for x in 0..w {
                    let at = |src: &[u8], xx: usize, yy: usize| -> i64 {
                        let xx = xx.clamp(0, w - 1);
                        let yy = yy.clamp(0, h - 1);
                        i64::from(src[yy * w + xx])
                    };
                    horizontal[y * w + x] = ((at(&frame.luma, x.saturating_sub(1), y)
                        + at(&frame.luma, x, y)
                        + at(&frame.luma, (x + 1).min(w - 1), y))
                        / 3) as u8;
                    vertical[y * w + x] = ((at(&horizontal, x, y.saturating_sub(1))
                        + at(&horizontal, x, y)
                        + at(&horizontal, x, (y + 1).min(h - 1)))
                        / 3) as u8;
                }
            }
            let luma = vertical
                .iter()
                .map(|&v| {
                    let hiss = rng.range(-9.0, 9.0);
                    (f64::from(v) * 0.92 + 7.0 + hiss).clamp(0.0, 255.0).round() as u8
                })
                .collect();
            Frame {
                luma,
                width: WIDTH,
                height: HEIGHT,
            }
        })
        .collect()
}

fn vhs_sound(sound: &Sound, rng: &mut Rng) -> Sound {
    let mut samples = Vec::with_capacity(sound.samples.len());
    let mut prev2 = 0.0f64;
    let mut prev = 0.0f64;
    for &s in &sound.samples {
        let x = f64::from(s);
        let filtered = (prev2 + x + prev) / 3.0;
        prev2 = prev;
        prev = x;
        let hiss = rng.range(-0.018, 0.018);
        samples.push(((filtered * 1.06 + hiss).clamp(-1.0, 1.0)) as f32);
    }
    Sound {
        samples,
        sample_rate: sound.sample_rate,
    }
}

/// The simulated re-encode: one bandwidth pass, a coarse quantizer and a
/// level shift.
fn reencode_frames(frames: &[Frame], rng: &mut Rng) -> Vec<Frame> {
    frames
        .iter()
        .map(|frame| {
            let w = frame.width as usize;
            let h = frame.height as usize;
            let mut filtered = vec![0u8; frame.luma.len()];
            for y in 0..h {
                for x in 0..w {
                    let at = |xx: usize| -> i64 {
                        let xx = xx.clamp(0, w - 1);
                        i64::from(frame.luma[y * w + xx])
                    };
                    filtered[y * w + x] =
                        ((at(x.saturating_sub(1)) + at(x) + at((x + 1).min(w - 1))) / 3) as u8;
                }
            }
            let levels = 48.0;
            let luma = filtered
                .iter()
                .map(|&v| {
                    let noise = rng.range(-3.0, 3.0);
                    let shifted = f64::from(v) * 0.96 + noise;
                    ((shifted / 255.0 * levels).round() * 255.0 / levels)
                        .clamp(0.0, 255.0)
                        .round() as u8
                })
                .collect();
            Frame {
                luma,
                width: WIDTH,
                height: HEIGHT,
            }
        })
        .collect()
}

fn reencode_sound(sound: &Sound, rng: &mut Rng) -> Sound {
    let mut samples = Vec::with_capacity(sound.samples.len());
    let mut prev2 = 0.0f64;
    let mut prev = 0.0f64;
    for &s in &sound.samples {
        let x = f64::from(s);
        let filtered = (prev2 + x + prev) / 3.0;
        prev2 = prev;
        prev = x;
        let noise = rng.range(-0.002, 0.002);
        let quantized = (filtered * 0.94 + noise) * 400.0;
        samples.push((quantized.round() / 400.0) as f32);
    }
    Sound {
        samples,
        sample_rate: sound.sample_rate,
    }
}

/// Six unrelated titles, each held as three copies of one recording: a clean
/// source, a simulated VHS capture and a simulated re-encode.
fn part_one_library() -> (Vec<Recording>, Vec<usize>) {
    let settings = MatchSettings::default();
    let mut recordings = Vec::new();
    let mut owners: Vec<usize> = Vec::new();
    for title in 0..6u64 {
        let t = title as f64;
        let theme = [400.0 + 400.0 * t, 600.0 + 400.0 * t, 800.0 + 400.0 * t];
        let content = [3000.0 + 100.0 * t, 3150.0 + 100.0 * t, 3300.0 + 100.0 * t];
        let gap_at = 0.62 + 0.05 * t;
        let data = title_data(0x51ED0000 + title * 7919, theme, content, gap_at);
        let copies = [
            (data.frames.clone(), data.sound.clone()),
            (
                vhs_frames(&data.frames, &mut Rng::new(title * 104729 + 11)),
                vhs_sound(&data.sound, &mut Rng::new(title * 104729 + 29)),
            ),
            (
                reencode_frames(&data.frames, &mut Rng::new(title * 104729 + 47)),
                reencode_sound(&data.sound, &mut Rng::new(title * 104729 + 67)),
            ),
        ];
        for (frames, sound) in copies {
            recordings.push(build_recording(&frames, &sound, &settings));
            owners.push(title as usize);
        }
    }
    (recordings, owners)
}

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

/// Precision and recall on matching pairs: every pair of copies of one
/// title is a true pair; every pair across two titles is not. The simulated
/// VHS capture and the simulated re-encode must still match their source.
#[test]
fn matching_pairs_reach_the_precision_and_recall_floors() {
    let settings = MatchSettings::default();
    let (recordings, owners) = part_one_library();
    let count = recordings.len();
    let (mut true_positives, mut false_positives, mut missed) = (0usize, 0usize, 0usize);
    for i in 0..count {
        for j in (i + 1)..count {
            let predicted = same_recording(&recordings[i], &recordings[j], &settings);
            let actual = owners[i] == owners[j];
            match (predicted, actual) {
                (true, true) => true_positives += 1,
                (true, false) => false_positives += 1,
                (false, true) => missed += 1,
                (false, false) => {}
            }
        }
    }
    assert!(
        true_positives + false_positives > 0,
        "no pair at all was predicted to match"
    );
    let precision = true_positives as f64 / (true_positives + false_positives) as f64;
    let recall = true_positives as f64 / (true_positives + missed) as f64;
    assert!(
        precision >= 0.98,
        "precision {precision:.4} is below 0.98 (matched {true_positives}, false {false_positives})"
    );
    assert!(
        recall >= 0.90,
        "recall {recall:.4} is below 0.90 (matched {true_positives}, missed {missed})"
    );
}

/// Zero false groupings on unrelated titles: no group, by copies or by
/// series, ever mixes two titles, and every group reports its copy count.
#[test]
fn unrelated_titles_never_group() {
    let settings = MatchSettings::default();
    let (recordings, owners) = part_one_library();
    let groupings = [
        copy_grouping(&recordings, &settings),
        series_grouping(&recordings, &settings),
    ];
    let mut grouped_total = 0usize;
    for grouping in &groupings {
        for group in &grouping.groups {
            let titles: BTreeSet<usize> = group.members.iter().map(|&m| owners[m]).collect();
            assert!(
                titles.len() <= 1,
                "a group mixes titles {titles:?} across members {:?}",
                group.members
            );
            assert_eq!(group.copies(), group.members.len());
            grouped_total += group.members.len();
        }
    }
    // The copies of one recording group together: every title keeps at
    // least two of its three copies in one group.
    let grouping = &groupings[0];
    for title in 0..6 {
        let held = grouping
            .groups
            .iter()
            .filter(|g| g.members.iter().any(|&m| owners[m] == title))
            .map(|g| g.members.iter().filter(|&&m| owners[m] == title).count())
            .sum::<usize>();
        assert!(held >= 2, "title {title} holds only {held} grouped copies");
    }
    assert!(grouped_total > 0);
}

/// Series grouping: the episodes of one series group together by their
/// opening audio and chapter hints; two series never group together.
#[test]
fn series_grouping_groups_episodes_and_keeps_series_apart() {
    let settings = MatchSettings::default();
    let mut recordings = Vec::new();
    let mut series_of: Vec<usize> = Vec::new();
    let mut episode_of: Vec<usize> = Vec::new();
    for series in 0..2u64 {
        let theme = if series == 0 {
            [600.0, 800.0, 1000.0]
        } else {
            [2600.0, 2800.0, 3000.0]
        };
        let gap_at = if series == 0 { 0.80 } else { 0.62 };
        for episode in 0..3u64 {
            let e = episode as f64;
            let content = if series == 0 {
                [1800.0 + 200.0 * e, 2000.0 + 200.0 * e, 2200.0 + 200.0 * e]
            } else {
                [3200.0 + 200.0 * e, 3400.0 + 200.0 * e, 3600.0 + 200.0 * e]
            };
            let data = title_data(
                0x5E51E000 + series * 104729 + episode * 1543,
                theme,
                content,
                gap_at,
            );
            for (frames, sound) in [
                (data.frames.clone(), data.sound.clone()),
                (
                    vhs_frames(&data.frames, &mut Rng::new(series * 31 + episode * 7 + 3)),
                    vhs_sound(&data.sound, &mut Rng::new(series * 31 + episode * 7 + 5)),
                ),
            ] {
                recordings.push(build_recording(&frames, &sound, &settings));
                series_of.push(series as usize);
                episode_of.push((series * 3 + episode) as usize);
            }
        }
    }
    let grouping = series_grouping(&recordings, &settings);
    for group in &grouping.groups {
        let series: BTreeSet<usize> = group.members.iter().map(|&m| series_of[m]).collect();
        assert!(
            series.len() <= 1,
            "a series group mixes series {series:?} across members {:?}",
            group.members
        );
    }
    // Every episode's two copies stand together, and every series stands
    // together as one group.
    assert_eq!(
        grouping.groups.len(),
        2,
        "two series, two groups: {grouping:?}"
    );
    for series in 0..2 {
        let members: Vec<usize> = (0..recordings.len())
            .filter(|&m| series_of[m] == series)
            .collect();
        let grouped = grouping.groups.iter().any(|g| {
            let owned: BTreeSet<usize> = g.members.iter().copied().collect();
            members.iter().all(|m| owned.contains(m))
        });
        assert!(grouped, "series {series} did not group as one");
    }
    for episode in 0..6 {
        let pair: Vec<usize> = (0..recordings.len())
            .filter(|&m| episode_of[m] == episode)
            .collect();
        let together = grouping.groups.iter().any(|g| {
            let owned: BTreeSet<usize> = g.members.iter().copied().collect();
            pair.iter().all(|m| owned.contains(m))
        });
        assert!(
            together,
            "episode {episode}'s copies did not group together"
        );
    }
}

/// The spectral peak frames pin the transform: a tone at an exact FFT bin
/// lands in that bin's quantized slot, two tones land in their own slots and
/// nothing else, and silence carries no peaks.
#[test]
fn spectral_peaks_pin_the_transform_to_known_tones() {
    let settings = MatchSettings::default();
    let n = settings.fft_size as usize;
    let slot = |bin: usize| -> u8 { (bin * 64 / (n / 2 + 1)) as u8 };
    let tone = |freq: f64, samples: &mut [f32]| {
        for (i, s) in samples.iter_mut().enumerate() {
            *s += (std::f64::consts::TAU * freq * i as f64 / f64::from(RATE)).sin() as f32 * 0.5;
        }
    };
    let frame_for = |freqs: &[f64]| -> Vec<Vec<u8>> {
        let mut samples = vec![0f32; n];
        for &freq in freqs {
            tone(freq, &mut samples);
        }
        spectral_peaks(
            &Sound {
                samples,
                sample_rate: RATE,
            },
            &settings,
        )
    };
    let one = frame_for(&[f64::from(RATE) * 40.0 / (n as f64)]);
    assert_eq!(one.len(), 1);
    assert_eq!(
        one[0],
        vec![slot(40)],
        "a tone at bin forty lands in slot forty"
    );
    let two = frame_for(&[
        f64::from(RATE) * 40.0 / (n as f64),
        f64::from(RATE) * 200.0 / (n as f64),
    ]);
    assert_eq!(two.len(), 1);
    let mut expected = vec![slot(40), slot(200)];
    expected.sort_unstable();
    assert_eq!(two[0], expected, "two tones land in their own slots");
    let quiet = frame_for(&[0.0]);
    assert_eq!(quiet.len(), 1);
    assert!(quiet[0].is_empty(), "silence carries no peaks");
}

/// The scene hash is pinned to the stability its format marker claims: the
/// DC term is dropped and every kept bit is thresholded against the kept
/// coefficients' own mean, so a level shift leaves the hash exactly
/// untouched, a varied picture hashes to something, and a flat picture does
/// not carry the same hash.
#[test]
fn the_scene_hash_is_stable_under_level_change() {
    let settings = MatchSettings::default();
    let luma: Vec<u8> = (0..WIDTH * HEIGHT)
        .map(|i| (10 + (i * 37) % 110) as u8)
        .collect();
    let frame = Frame {
        luma: luma.clone(),
        width: WIDTH,
        height: HEIGHT,
    };
    let base = scene_hash(&frame, &settings);
    assert_ne!(base, 0, "a varied picture hashes to something");
    let lifted = Frame {
        luma: luma.iter().map(|&v| v + 30).collect(),
        width: WIDTH,
        height: HEIGHT,
    };
    assert_eq!(
        base,
        scene_hash(&lifted, &settings),
        "a level shift leaves the hash untouched"
    );
    let flat = Frame {
        luma: vec![200; (WIDTH * HEIGHT) as usize],
        width: WIDTH,
        height: HEIGHT,
    };
    assert_ne!(
        base,
        scene_hash(&flat, &settings),
        "a different picture carries a different hash"
    );
}

/// Chapter hints: the title card that opens a recording and the silent gap
/// it carries are both found, at their measured positions.
#[test]
fn chapter_hints_carry_the_title_card_and_the_silence() {
    let settings = MatchSettings::default();
    let data = title_data(
        0x1234ABCD,
        [400.0, 600.0, 800.0],
        [3000.0, 3150.0, 3300.0],
        0.75,
    );
    let recording = build_recording(&data.frames, &data.sound, &settings);
    let cards: Vec<_> = recording
        .chapter_hints
        .iter()
        .filter(|h| h.kind == HintKind::TitleCard)
        .collect();
    let silences: Vec<_> = recording
        .chapter_hints
        .iter()
        .filter(|h| h.kind == HintKind::Silence)
        .collect();
    assert_eq!(
        cards.len(),
        1,
        "exactly one title card, found {:?}",
        recording.chapter_hints
    );
    assert_eq!(
        silences.len(),
        1,
        "exactly one silence run, found {:?}",
        recording.chapter_hints
    );
    assert!(cards[0].at < 0.05, "the title card opens the recording");
    assert!(
        (silences[0].at - 0.75).abs() < 0.02,
        "the silence sits where the recording places it"
    );
    assert!(silences[0].span > 0.05);
    // The hints survive the simulated capture: the copy carries the same
    // structure at the same positions.
    let captured = build_recording(
        &vhs_frames(&data.frames, &mut Rng::new(31337)),
        &vhs_sound(&data.sound, &mut Rng::new(31339)),
        &settings,
    );
    assert!(
        chapter_hint_similarity(&recording, &captured, &settings) >= 0.99,
        "the capture carries the same chapter hints"
    );
}

/// Stored records round-trip with their readable format markers (R21), a
/// parsed record still matches its own copy, and a record with an unknown
/// marker is rejected rather than guessed at.
#[test]
fn stored_records_round_trip_with_their_format_markers() {
    let settings = MatchSettings::default();
    let data = title_data(
        0x7E57B00D,
        [400.0, 600.0, 800.0],
        [3000.0, 3150.0, 3300.0],
        0.70,
    );
    let recording = build_recording(&data.frames, &data.sound, &settings);
    let record = StoredRecord::new("SAMPLE_TITLE_RIP", &recording);
    let text = record.to_json();
    assert!(text.contains(SCENE_HASH_FORMAT));
    assert!(text.contains(SPECTRAL_PEAK_FORMAT));
    let parsed = StoredRecord::from_json(&text).expect("the record round-trips");
    assert_eq!(parsed.record_id, "SAMPLE_TITLE_RIP");
    assert_eq!(parsed.recording.scene_hashes, recording.scene_hashes);
    assert_eq!(parsed.recording.audio_frames, recording.audio_frames);
    assert_eq!(parsed.recording.chapter_hints, recording.chapter_hints);
    let captured = build_recording(
        &vhs_frames(&data.frames, &mut Rng::new(991)),
        &vhs_sound(&data.sound, &mut Rng::new(997)),
        &settings,
    );
    assert!(
        same_recording(&parsed.recording, &captured, &settings),
        "a parsed record still matches its own copy"
    );
    let foreign = text.replace(SCENE_HASH_FORMAT, "unknown.format");
    assert!(
        StoredRecord::from_json(&foreign).is_err(),
        "an unknown format marker is rejected"
    );
}

/// Stored records carry no user or machine identity (R16): every key in a
/// stored record is measurement data, and no key names a host, a user, a
/// path, a machine, a time or a date.
#[test]
fn fingerprints_carry_no_user_or_machine_identity() {
    let settings = MatchSettings::default();
    let data = title_data(
        0xC0FFEE01,
        [400.0, 600.0, 800.0],
        [3000.0, 3150.0, 3300.0],
        0.70,
    );
    let recording = build_recording(&data.frames, &data.sound, &settings);
    let record = StoredRecord::new("SAMPLE_TITLE_RIP", &recording);
    let value: serde_json::Value = serde_json::from_str(&record.to_json()).expect("parse record");
    let allowed = [
        "record_id",
        "scene_format",
        "scene_hashes",
        "audio_format",
        "audio_frames",
        "audio_sample_rate",
        "audio_frame_hop",
        "frame_count",
        "chapter_hints",
        "kind",
        "at",
        "span",
    ];
    let mut keys: Vec<String> = Vec::new();
    collect_keys(&value, &mut keys);
    for key in &keys {
        assert!(
            allowed.contains(&key.as_str()),
            "stored record carries the key {key:?}, which is not measurement data"
        );
        for forbidden in [
            "host", "user", "path", "machine", "time", "date", "name", "clock",
        ] {
            assert!(
                !key.contains(forbidden),
                "stored record key {key:?} names {forbidden:?}"
            );
        }
    }
}

fn collect_keys(value: &serde_json::Value, out: &mut Vec<String>) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                out.push(key.clone());
                collect_keys(child, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_keys(item, out);
            }
        }
        _ => {}
    }
}

/// Fingerprints are deterministic: the same content measured twice gives
/// the same stored record, byte for byte.
#[test]
fn fingerprints_are_deterministic() {
    let settings = MatchSettings::default();
    let data = title_data(
        0xDEADBEEF,
        [400.0, 600.0, 800.0],
        [3000.0, 3150.0, 3300.0],
        0.70,
    );
    let first = build_recording(&data.frames, &data.sound, &settings);
    let second = build_recording(&data.frames, &data.sound, &settings);
    assert_eq!(
        StoredRecord::new("SAMPLE_TITLE_RIP", &first).to_json(),
        StoredRecord::new("SAMPLE_TITLE_RIP", &second).to_json()
    );
}
