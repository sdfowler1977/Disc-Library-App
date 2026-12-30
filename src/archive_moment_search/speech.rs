//! Timed transcripts, acoustic voice/sound-scene analysis, local spoken-example
//! matching, query-time audio DTW, and open-vocabulary acoustic-phonetic spotting.
use super::{check, Event, Options, R};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::{
    mkv, mp4,
    source::{detect, SourceKind},
};
use disc_library::captions_engine as captions;
use disc_library::spoken_language::{speech_timeline, AnalysisConfig, SpeechFrame, SPEECH_HOP_MS};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub(super) const ACOUSTIC_MEL_LEN: usize = 16;
pub(super) const PHONETIC_CLASSES: usize = 8;
pub(super) const ACOUSTIC_HOP_MS: u64 = SPEECH_HOP_MS * 2;

/// Compact acoustic + phonetic descriptor stored per 40ms hop in the index,
/// enabling query-time audio-clip DTW and open-vocabulary phonetic spoken term
/// spotting without re-decoding the archive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AcousticFrame {
    pub start_ms: u64,
    pub speech: bool,
    pub mel: [i8; ACOUSTIC_MEL_LEN],
    pub phone: [u8; PHONETIC_CLASSES],
}

pub(super) fn sidecars(path: &Path) -> Vec<PathBuf> {
    ["srt", "vtt", "ass", "ssa", "ttml", "scc", "mcc"]
        .into_iter()
        .flat_map(|ext| {
            [
                path.with_extension(ext),
                path.with_extension(ext.to_ascii_uppercase()),
            ]
        })
        .filter(|p| p.is_file() && p != path)
        .collect()
}

pub(super) fn transcripts(
    path: &Path,
    sidecars: &[PathBuf],
    duration: u64,
    events: &mut Vec<Event>,
    cancel: &AtomicBool,
) -> R<()> {
    let mut add = |start: u64, end: u64, text: &str, origin: &str| {
        let end = end.min(duration);
        let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if start < end && !text.is_empty() {
            events.push(Event::new(start, end, "speech", origin, text, 1.));
        }
    };
    for p in sidecars {
        check(cancel)?;
        let body = fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let cues = match super::extension(p).as_str() {
            "srt" => captions::parse_srt(&body),
            "vtt" => captions::parse_vtt(&body),
            "ass" | "ssa" => captions::parse_ass(&body).map(|doc| doc.to_cues()),
            "ttml" => captions::parse_ttml(&body),
            "scc" => captions::parse_scc(&body),
            "mcc" => captions::parse_mcc(&body),
            _ => unreachable!(),
        }
        .map_err(|e| format!("{}: {e}", p.display()))?;
        for cue in cues {
            add(cue.start_ms, cue.end_ms, &cue.text, "sidecar");
        }
    }
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    match detect(path) {
        Ok(SourceKind::Mp4) => {
            let media = mp4::read_tracks_budgeted(
                path,
                crate::memory_budget::effective_config().mode.is_yolo(),
            )?;
            for track in media
                .tracks()
                .iter()
                .filter(|t| t.is_subtitle() && matches!(t.codec.as_str(), "tx3g" | "text"))
            {
                let ms = |t: u64| -> R<u64> {
                    (u128::from(t) * 1000)
                        .checked_div(u128::from(track.timescale))
                        .and_then(|x| u64::try_from(x).ok())
                        .ok_or("Invalid subtitle time".into())
                };
                for span in track.presentation_timeline()?.samples {
                    check(cancel)?;
                    let data = mp4::read_sample(&mut file, track, span.decode_index)?;
                    if data.is_empty() {
                        continue;
                    }
                    let len = u16::from_be_bytes(
                        data.get(..2)
                            .ok_or("Missing timed text length")?
                            .try_into()
                            .unwrap(),
                    ) as usize;
                    let body = data.get(2..2 + len).ok_or("Truncated timed text")?;
                    let text = if body.starts_with(&[0xfe, 0xff]) || body.starts_with(&[0xff, 0xfe])
                    {
                        let units = body[2..]
                            .chunks_exact(2)
                            .map(|p| {
                                if body[0] == 0xfe {
                                    u16::from_be_bytes([p[0], p[1]])
                                } else {
                                    u16::from_le_bytes([p[0], p[1]])
                                }
                            })
                            .collect::<Vec<_>>();
                        String::from_utf16(&units).map_err(|e| e.to_string())?
                    } else {
                        std::str::from_utf8(body)
                            .map_err(|e| e.to_string())?
                            .to_owned()
                    };
                    add(
                        ms(span.pts)?,
                        ms(span.pts.saturating_add(span.duration))?,
                        &text,
                        "embedded",
                    );
                }
            }
        }
        Ok(SourceKind::Matroska) => {
            let index = mkv::index_mkv_media(path)?;
            let mut data = Vec::new();
            for t in index.tracks.iter().filter(|t| {
                matches!(
                    t.codec_id.as_str(),
                    "S_TEXT/UTF8" | "S_TEXT/ASS" | "S_TEXT/SSA" | "S_TEXT/WEBVTT"
                )
            }) {
                let spans: Vec<_> = index
                    .blocks
                    .iter()
                    .filter(|b| b.track_number == t.track_number)
                    .collect();
                for (i, b) in spans.iter().enumerate() {
                    check(cancel)?;
                    mkv::read_mkv_block_span(&mut file, b, &mut data)?;
                    let raw = std::str::from_utf8(&data).map_err(|e| e.to_string())?;
                    let end = b
                        .duration_ms
                        .map(|d| b.pts_ms.saturating_add(d))
                        .unwrap_or_else(|| spans.get(i + 1).map_or(duration, |next| next.pts_ms));
                    if matches!(t.codec_id.as_str(), "S_TEXT/ASS" | "S_TEXT/SSA") {
                        add(
                            b.pts_ms,
                            end,
                            &captions::strip_ass_markup(raw.splitn(9, ',').last().unwrap_or("")),
                            "embedded",
                        );
                    } else {
                        add(b.pts_ms, end, raw, "embedded");
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Convert measured acoustic features of one frame into an 8-class soft
/// acoustic-phonetic posterior:
/// 0: silence, 1: front vowel (/i,e/), 2: open vowel (/a,ae/),
/// 3: back vowel (/o,u/), 4: nasal (/m,n,ng/), 5: liquid/glide (/l,r,w,y/),
/// 6: voiced fricative (/v,z/), 7: unvoiced fricative/stop (/s,sh,f,p,t,k/).
fn phonetic_posterior(f: &SpeechFrame) -> [f32; PHONETIC_CLASSES] {
    let mut p = [0.02f32; PHONETIC_CLASSES];
    if !f.speech {
        p[0] = 0.86;
        return normalize_posterior(p);
    }
    let f1 = f.formants[0];
    let f2 = f.formants[1];
    match f.phone_hint {
        2 => {
            // Vowel nucleus: split front / open / back by measured F1 and F2.
            if f2 > 1650.0 {
                p[1] += 0.65;
                p[2] += 0.15;
            } else if f1 > 560.0 {
                p[2] += 0.65;
                p[1] += 0.12;
                p[3] += 0.12;
            } else {
                p[3] += 0.65;
                p[2] += 0.15;
            }
            p[5] += 0.08;
        }
        3 => {
            p[4] += 0.72;
            p[5] += 0.15;
            p[3] += 0.08;
        }
        4 => {
            if f.voicing > 0.35 {
                p[6] += 0.62;
                p[7] += 0.25;
            } else {
                p[7] += 0.75;
                p[6] += 0.15;
            }
        }
        _ => {
            // General consonant: separate unvoiced burst/frication, voiced fricative, liquid.
            if f.voicing < 0.28 || f.zcr > 2200.0 || f.centroid_hz > 2600.0 {
                p[7] += 0.58;
                p[6] += 0.20;
            } else if f.centroid_hz > 1400.0 {
                p[6] += 0.45;
                p[5] += 0.35;
            } else {
                p[5] += 0.55;
                p[4] += 0.25;
            }
        }
    }
    normalize_posterior(p)
}

fn normalize_posterior(mut p: [f32; PHONETIC_CLASSES]) -> [f32; PHONETIC_CLASSES] {
    let sum: f32 = p.iter().sum();
    if sum > f32::EPSILON {
        for v in &mut p {
            *v /= sum;
        }
    }
    p
}

pub(super) fn compact_acoustic(frames: &[SpeechFrame]) -> Vec<AcousticFrame> {
    let mut out = Vec::with_capacity(frames.len().div_ceil(2));
    for pair in frames.chunks(2) {
        let mut mel = [0.0f32; ACOUSTIC_MEL_LEN];
        let mut phone = [0.0f32; PHONETIC_CLASSES];
        let mut speech = false;
        for f in pair {
            speech |= f.speech;
            for b in 0..ACOUSTIC_MEL_LEN {
                mel[b] += 0.5 * (f.spectrum[b * 2] + f.spectrum[b * 2 + 1]);
            }
            let post = phonetic_posterior(f);
            for k in 0..PHONETIC_CLASSES {
                phone[k] += post[k];
            }
        }
        let inv = 1.0 / pair.len() as f32;
        for v in &mut mel {
            *v *= inv;
        }
        let norm = mel.iter().map(|v| v * v).sum::<f32>().sqrt().max(f32::EPSILON);
        let qmel = std::array::from_fn(|b| {
            ((mel[b] / norm) * 127.0).clamp(-127.0, 127.0).round() as i8
        });
        for v in &mut phone {
            *v *= inv;
        }
        let qphone = std::array::from_fn(|k| (phone[k] * 255.0).clamp(0.0, 255.0).round() as u8);
        out.push(AcousticFrame {
            start_ms: pair[0].start_ms,
            speech,
            mel: qmel,
            phone: qphone,
        });
    }
    out
}

pub(super) struct Example {
    word: String,
    frames: Vec<SpeechFrame>,
}

pub(super) fn examples(paths: &[PathBuf], workers: usize, cancel: &AtomicBool) -> R<Vec<Example>> {
    paths
        .iter()
        .map(|p| {
            check(cancel)?;
            let track = crate::audio_mastering::read_wave(p)?;
            let (_, mut frames, _) = speech_timeline(
                &track.samples,
                track.channels,
                track.sample_rate,
                AnalysisConfig {
                    workers,
                    ..Default::default()
                },
                cancel,
            )?;
            let a = frames
                .iter()
                .position(|f| f.speech)
                .ok_or_else(|| format!("No speech in {}", p.display()))?;
            let b = frames.iter().rposition(|f| f.speech).unwrap();
            let word = p
                .file_stem()
                .and_then(|n| n.to_str())
                .ok_or("Invalid spoken example name")?
                .replace('_', " ");
            Ok(Example {
                word,
                frames: frames.drain(a..=b).collect(),
            })
        })
        .collect()
}

/// Extract compact acoustic frames for a search-time reference audio clip.
pub(super) fn reference_audio_frames(
    path: &Path,
    workers: usize,
    cancel: &AtomicBool,
) -> R<(String, Vec<AcousticFrame>)> {
    check(cancel)?;
    let tracks = super::media::audio(path)?;
    let track = tracks
        .into_iter()
        .find(|t| t.channels > 0 && t.sample_rate > 0 && t.frames() > 0)
        .ok_or_else(|| format!("No decodable audio in {}", path.display()))?;
    let (_, frames, _) = speech_timeline(
        &track.samples,
        track.channels,
        track.sample_rate,
        AnalysisConfig {
            workers,
            ..Default::default()
        },
        cancel,
    )?;
    let mut compact = compact_acoustic(&frames);
    if let (Some(a), Some(b)) = (
        compact.iter().position(|f| f.speech),
        compact.iter().rposition(|f| f.speech),
    ) {
        compact = compact.drain(a..=b).collect();
    }
    if compact.is_empty() {
        return Err(format!("No acoustic frames in {}", path.display()));
    }
    let name = path
        .file_stem()
        .and_then(|n| n.to_str())
        .unwrap_or("audio query")
        .replace('_', " ");
    Ok((name, compact))
}

/// Search-time audio-conditioned matching against stored `AcousticFrame`s in
/// the index via subsequence DTW over quantized 16-band log-mel cosine similarity.
pub(super) fn match_audio_query(
    name: &str,
    query: &[AcousticFrame],
    frames: &[AcousticFrame],
    confidence: f64,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    if query.is_empty() || frames.is_empty() {
        return Ok(Vec::new());
    }
    #[derive(Clone, Copy)]
    struct PathCost {
        cost: f32,
        start: usize,
        length: usize,
    }
    let n = query.len();
    let empty = PathCost {
        cost: f32::INFINITY,
        start: 0,
        length: 0,
    };
    let mut prior = vec![empty; n + 1];
    let mut row = prior.clone();
    let mut matches: Vec<Event> = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        check(cancel)?;
        prior[0] = PathCost {
            cost: 0.,
            start: i,
            length: 0,
        };
        for (j, reference) in query.iter().enumerate() {
            let dot: f32 = frame
                .mel
                .iter()
                .zip(&reference.mel)
                .map(|(&a, &b)| f32::from(a) * f32::from(b))
                .sum();
            let cosine = (dot / (127.0 * 127.0)).clamp(-1.0, 1.0);
            let mut p = prior[j];
            for other in [prior[j + 1], row[j]] {
                if other.cost < p.cost {
                    p = other;
                }
            }
            row[j + 1] = PathCost {
                cost: p.cost + (1. - cosine),
                start: p.start,
                length: p.length + 1,
            };
        }
        std::mem::swap(&mut row, &mut prior);
        let path = prior[n];
        let score = (1. - f64::from(path.cost) / path.length.max(1) as f64).clamp(0., 1.);
        if score < confidence {
            continue;
        }
        let hit = Event::new(
            frames[path.start].start_ms,
            frame.start_ms + ACOUSTIC_HOP_MS,
            "speech",
            "audio match",
            name.to_owned(),
            score,
        );
        if let Some(last) = matches.last_mut().filter(|e| e.end > hit.start) {
            if last.confidence < score {
                *last = hit;
            }
        } else {
            matches.push(hit);
        }
    }
    Ok(matches)
}

/// Pure-Rust grapheme-to-phonetic-class converter mapping any Latin/English
/// word or phrase into a target sequence of 8-class acoustic-phonetic vectors.
pub(super) fn text_to_phonetic(text: &str) -> Vec<[f32; PHONETIC_CLASSES]> {
    let mut seq = Vec::new();
    let one = |class: usize, secondary: Option<(usize, f32)>| {
        let mut v = [0.0f32; PHONETIC_CLASSES];
        if let Some((sec, w)) = secondary {
            v[class] = 1.0 - w;
            v[sec] = w;
        } else {
            v[class] = 1.0;
        }
        v
    };
    for raw_word in text.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()) {
        let chars: Vec<char> = raw_word.to_lowercase().chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            let next = chars.get(i + 1).copied();
            // Silent trailing 'e' on multi-syllable/3+ letter words.
            if i + 1 == chars.len() && c == 'e' && chars.len() >= 3 {
                i += 1;
                continue;
            }
            // Common digraphs
            if let Some(n) = next {
                match (c, n) {
                    ('s', 'h') | ('c', 'h') | ('t', 'h') | ('p', 'h') | ('w', 'h') => {
                        seq.push(one(7, Some((6, 0.15))));
                        seq.push(one(7, Some((6, 0.15))));
                        i += 2;
                        continue;
                    }
                    ('n', 'g') => {
                        seq.push(one(4, Some((5, 0.15))));
                        i += 2;
                        continue;
                    }
                    ('e', 'e') | ('e', 'a') | ('i', 'e') | ('e', 'i') | ('a', 'i') | ('a', 'y') => {
                        seq.push(one(1, Some((2, 0.15))));
                        seq.push(one(1, Some((2, 0.15))));
                        i += 2;
                        continue;
                    }
                    ('o', 'o') | ('o', 'u') | ('o', 'w') | ('o', 'a') | ('a', 'u') | ('a', 'w') => {
                        seq.push(one(3, Some((2, 0.15))));
                        seq.push(one(3, Some((2, 0.15))));
                        i += 2;
                        continue;
                    }
                    _ => {}
                }
            }
            match c {
                'i' | 'e' | 'y' => {
                    seq.push(one(1, Some((2, 0.2))));
                    seq.push(one(1, Some((2, 0.2))));
                }
                'a' => {
                    seq.push(one(2, Some((1, 0.15))));
                    seq.push(one(2, Some((3, 0.15))));
                }
                'o' | 'u' => {
                    seq.push(one(3, Some((2, 0.2))));
                    seq.push(one(3, Some((2, 0.2))));
                }
                'm' | 'n' => {
                    seq.push(one(4, Some((5, 0.15))));
                }
                'l' | 'r' | 'w' => {
                    seq.push(one(5, Some((3, 0.15))));
                }
                'v' | 'z' | 'j' | 'b' | 'd' | 'g' => {
                    seq.push(one(6, Some((5, 0.2))));
                }
                's' | 'f' | 'h' | 'p' | 't' | 'k' | 'c' | 'q' | 'x' => {
                    seq.push(one(7, Some((6, 0.15))));
                }
                _ => {}
            }
            i += 1;
        }
    }
    seq
}

/// Open-vocabulary spoken term spotting against uncaptioned audio using
/// subsequence DTW between G2P phonetic-class targets and stored framewise
/// acoustic-phonetic posteriors.
pub(super) fn match_phonetic_query(
    phrase: &str,
    frames: &[AcousticFrame],
    confidence: f64,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    let targets = text_to_phonetic(phrase);
    if targets.len() < 4 || frames.len() < 4 {
        return Ok(Vec::new());
    }
    #[derive(Clone, Copy)]
    struct PathCost {
        cost: f32,
        start: usize,
        length: usize,
    }
    let n = targets.len();
    let empty = PathCost {
        cost: f32::INFINITY,
        start: 0,
        length: 0,
    };
    let mut prior = vec![empty; n + 1];
    let mut row = prior.clone();
    let mut matches: Vec<Event> = Vec::new();
    let max_len = (n * 4).max(n + 6);
    let min_len = (n / 2).max(3);
    for (i, frame) in frames.iter().enumerate() {
        check(cancel)?;
        prior[0] = PathCost {
            cost: 0.,
            start: i,
            length: 0,
        };
        let mut norm_p = [0.0f32; PHONETIC_CLASSES];
        let mut p_norm_sq = 0.0f32;
        for k in 0..PHONETIC_CLASSES {
            let v = f32::from(frame.phone[k]) / 255.0;
            norm_p[k] = v;
            p_norm_sq += v * v;
        }
        let p_norm = p_norm_sq.sqrt().max(f32::EPSILON);
        for (j, target) in targets.iter().enumerate() {
            let t_norm = target
                .iter()
                .map(|v| v * v)
                .sum::<f32>()
                .sqrt()
                .max(f32::EPSILON);
            let dot: f32 = norm_p.iter().zip(target).map(|(a, b)| a * b).sum();
            let sim = if frame.speech {
                (dot / (p_norm * t_norm)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut p = prior[j];
            for other in [prior[j + 1], row[j]] {
                if other.cost < p.cost {
                    p = other;
                }
            }
            row[j + 1] = PathCost {
                cost: p.cost + (1.0 - sim),
                start: p.start,
                length: p.length + 1,
            };
        }
        std::mem::swap(&mut row, &mut prior);
        let path = prior[n];
        if !frame.speech || path.length < min_len || path.length > max_len {
            continue;
        }
        let score = (1.0 - f64::from(path.cost) / path.length as f64).clamp(0.0, 1.0);
        if score < confidence {
            continue;
        }
        let hit = Event::new(
            frames[path.start].start_ms,
            frame.start_ms + ACOUSTIC_HOP_MS,
            "speech",
            "phonetic match",
            phrase.to_owned(),
            score,
        );
        if let Some(last) = matches.last_mut().filter(|e| e.end > hit.start) {
            if last.confidence < score {
                *last = hit;
            }
        } else {
            matches.push(hit);
        }
    }
    Ok(matches)
}

// Subsequence dynamic time warping. A fresh start is allowed at every input
// hop. Retain two rows and the winning origin instead of an audio-sized matrix.
fn locate(
    example: &Example,
    frames: &[SpeechFrame],
    confidence: f64,
    cancel: &AtomicBool,
) -> R<Vec<Event>> {
    #[derive(Clone, Copy)]
    struct PathCost {
        cost: f32,
        start: usize,
        length: usize,
    }
    let n = example.frames.len();
    let empty = PathCost {
        cost: f32::INFINITY,
        start: 0,
        length: 0,
    };
    let mut prior = vec![empty; n + 1];
    let mut row = prior.clone();
    let mut matches: Vec<Event> = Vec::new();
    for (i, frame) in frames.iter().enumerate() {
        check(cancel)?;
        prior[0] = PathCost {
            cost: 0.,
            start: i,
            length: 0,
        };
        for (j, reference) in example.frames.iter().enumerate() {
            let cosine = frame
                .spectrum
                .iter()
                .zip(&reference.spectrum)
                .map(|(a, b)| a * b)
                .sum::<f32>();
            let mut p = prior[j];
            for other in [prior[j + 1], row[j]] {
                if other.cost < p.cost {
                    p = other;
                }
            }
            row[j + 1] = PathCost {
                cost: p.cost + (1. - cosine.clamp(-1., 1.)),
                start: p.start,
                length: p.length + 1,
            };
        }
        std::mem::swap(&mut row, &mut prior);
        let path = prior[n];
        let score = (1. - f64::from(path.cost) / path.length as f64).clamp(0., 1.);
        if !frame.speech || score < confidence {
            continue;
        }
        let hit = Event::new(
            frames[path.start].start_ms,
            frame.start_ms + SPEECH_HOP_MS,
            "speech",
            "acoustic match",
            example.word.clone(),
            score,
        );
        if let Some(last) = matches.last_mut().filter(|e| e.end > hit.start) {
            if last.confidence < score {
                *last = hit;
            }
        } else {
            matches.push(hit);
        }
    }
    Ok(matches)
}

pub(super) fn analyze(
    track: &Soundtrack,
    examples: &[Example],
    opts: &Options,
    workers: usize,
    events: &mut Vec<Event>,
    cancel: &AtomicBool,
) -> R<(usize, Vec<AcousticFrame>)> {
    check(cancel)?;
    if track.channels == 0 || track.sample_rate == 0 || track.frames() == 0 {
        return Err("Empty audio track".into());
    }
    let config = AnalysisConfig {
        workers,
        minimum_confidence: opts.language_confidence,
        ..Default::default()
    };
    let (report, frames, active) = speech_timeline(
        &track.samples,
        track.channels,
        track.sample_rate,
        config,
        cancel,
    )?;
    check(cancel)?;
    let mut spans: Vec<(u64, u64)> = Vec::new();
    let mut music_spans: Vec<(u64, u64)> = Vec::new();
    let mut tone_spans: Vec<(u64, u64)> = Vec::new();
    for f in &frames {
        let end = f.start_ms + SPEECH_HOP_MS;
        if f.speech {
            if let Some(last) = spans
                .last_mut()
                .filter(|s| f.start_ms <= s.1.saturating_add(opts.pause))
            {
                last.1 = end;
            } else {
                spans.push((f.start_ms, end));
            }
        } else if f.music {
            if let Some(last) = music_spans
                .last_mut()
                .filter(|s| f.start_ms <= s.1.saturating_add(opts.pause))
            {
                last.1 = end;
            } else {
                music_spans.push((f.start_ms, end));
            }
            if f.flatness < 0.06 && f.voicing > 0.72 && f.energy_db > -35.0 {
                if let Some(last) = tone_spans
                    .last_mut()
                    .filter(|s| f.start_ms <= s.1.saturating_add(opts.pause))
                {
                    last.1 = end;
                } else {
                    tone_spans.push((f.start_ms, end));
                }
            }
        }
    }
    for (start, end) in spans {
        let mut desc = "speech voice dialogue".to_owned();
        if let Some(segment) = report.segments.iter().find(|s| {
            !report.uncertain
                && s.confidence >= opts.language_confidence
                && start < s.end_ms
                && end > s.start_ms
        }) {
            desc.push_str(&format!(" {} {}", segment.language_name, segment.language));
        }
        events.push(Event::new(
            start,
            end,
            "speech",
            "voice activity",
            desc,
            1.0,
        ));
    }
    for (start, end) in music_spans {
        if end.saturating_sub(start) >= 240 {
            events.push(Event::new(
                start,
                end,
                "speech",
                "audio scene",
                "music melody song".into(),
                0.85,
            ));
        }
    }
    for (start, end) in tone_spans {
        if end.saturating_sub(start) >= 180 {
            events.push(Event::new(
                start,
                end,
                "speech",
                "audio scene",
                "tone alarm beep".into(),
                0.85,
            ));
        }
    }
    for example in examples {
        events.extend(locate(example, &frames, opts.speech_confidence, cancel)?);
    }
    let acoustic = compact_acoustic(&frames);
    Ok((active, acoustic))
}
