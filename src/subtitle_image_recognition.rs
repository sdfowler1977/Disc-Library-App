//! Reading image subtitles and turning them into timed text.
//!
//! The recognizer reads the picture of a subtitle, cuts it into lines, words
//! and letters, and compares every letter with the shapes of the product's
//! own font. A word that is read with low confidence is looked at again: a
//! single letter is changed to each of the letters the matcher held in
//! reserve, and the change that makes a word of the language's word list is
//! taken. The text is written as a SubRip or WebVTT file, or muxed into a
//! movie beside the picture and sound it belongs to, where the original
//! subtitle track can be kept beside it.

pub mod font;
pub mod language;
pub mod layout;
pub mod sources;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use serde_json::{json, Value};

use crate::media_pipeline::mux::{self, MuxRequest, SubtitleSample, SubtitleTrack};
use crate::media_pipeline::types::MediaTags;
use crate::subtitles_chapters::{
    srt_render, tx3g_render_cues, vtt_render, Cue, Tx3gBoxRecord, Tx3gStyleRecord,
};

use sources::{Frame, Source};

/// The name the operation is called by.
pub const OPERATION_NAME: &str = "subtitle_image_recognition";

/// The text formats the operation writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextFormat {
    /// The SubRip format, the one every player reads.
    SubRip,
    /// The WebVTT format, the one the web reads.
    WebVtt,
    /// The timed-text format a movie carries.
    Tx3g,
}

impl TextFormat {
    /// The name of the format, as it is written in a report.
    pub fn name(&self) -> &'static str {
        match self {
            TextFormat::SubRip => "subrip",
            TextFormat::WebVtt => "webvtt",
            TextFormat::Tx3g => "timed-text",
        }
    }

    /// The format a name holds.
    fn parse(name: &str) -> Option<TextFormat> {
        match name.trim().to_ascii_lowercase().as_str() {
            "srt" | "subrip" => Some(TextFormat::SubRip),
            "vtt" | "webvtt" => Some(TextFormat::WebVtt),
            "tx3g" | "text" | "mov_text" => Some(TextFormat::Tx3g),
            _ => None,
        }
    }
}

/// What the operation does with the original subtitles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The text is written and the original is left out.
    Convert,
    /// The original track is kept and no text is written.
    Keep,
    /// The text is written and the original track is kept beside it.
    Both,
}

impl Mode {
    /// The name of the mode, as it is written in a report.
    pub fn name(&self) -> &'static str {
        match self {
            Mode::Convert => "convert",
            Mode::Keep => "keep",
            Mode::Both => "both",
        }
    }

    /// The mode a name holds.
    fn parse(name: &str) -> Option<Mode> {
        match name.trim().to_ascii_lowercase().as_str() {
            "convert" => Some(Mode::Convert),
            "keep" => Some(Mode::Keep),
            "both" => Some(Mode::Both),
            _ => None,
        }
    }
}

/// The options the operation request asks for.
#[derive(Clone, Debug)]
pub struct Options {
    /// The file holding the image subtitles.
    pub source: PathBuf,
    /// The file to write.
    pub output: PathBuf,
    /// The format of the text.
    pub format: TextFormat,
    /// What to do with the original subtitles.
    pub mode: Mode,
    /// The language the text is read in.
    pub language: String,
    /// The language of the subtitle track to read, when the source is a movie
    /// that holds more than one.
    pub track_language: String,
    /// The time to move every cue by, in milliseconds.
    pub offset_ms: i64,
    /// The confidence below which a cue is held for review.
    pub minimum_confidence: f32,
    /// The confidence below which a word is looked at again.
    pub review_threshold: f32,
    /// The gap in pixels that starts a new word, or zero to let the line
    /// measure it.
    pub space_gap: usize,
    /// The number of workers to read the frames with.
    pub workers: usize,
    /// Whether an existing output is written over.
    pub overwrite: bool,
    /// The file to write the report to.
    pub report: Option<PathBuf>,
}

impl Options {
    /// Whether the output is a movie rather than a text file.
    pub fn writes_movie(&self) -> bool {
        is_movie_path(&self.output)
    }
}

/// Whether a path names a movie the operation can write into.
fn is_movie_path(path: &Path) -> bool {
    matches!(
        path.extension()
            .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
            .unwrap_or_default()
            .as_str(),
        "mp4" | "m4v" | "mov"
    )
}

/// The format the output of a path takes when the request does not say.
fn default_format(path: &Path) -> TextFormat {
    match path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default()
        .as_str()
    {
        "vtt" => TextFormat::WebVtt,
        "mp4" | "m4v" | "mov" => TextFormat::Tx3g,
        _ => TextFormat::SubRip,
    }
}

/// The options the operation request asks for.
pub fn options_from_request(request: &Value) -> Result<Options, String> {
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs a source of image subtitles"))?;
    let output = request
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or_else(|| format!("{OPERATION_NAME}: needs an output path"))?;
    let output_path = PathBuf::from(output);
    let format = match request.get("format").and_then(Value::as_str) {
        Some(name) => TextFormat::parse(name).ok_or_else(|| {
            format!(
                "unknown {OPERATION_NAME} format {name}; expected one of srt, vtt, tx3g"
            )
        })?,
        None => default_format(&output_path),
    };
    let mode = match request.get("mode").and_then(Value::as_str) {
        Some(name) => Mode::parse(name).ok_or_else(|| {
            format!("unknown {OPERATION_NAME} mode {name}; expected one of convert, keep, both")
        })?,
        None => Mode::Convert,
    };
    let language = request
        .get("language")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("eng")
        .to_ascii_lowercase();
    let track_language = request
        .get("track_language")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("")
        .to_ascii_lowercase();
    let offset_ms = request
        .get("offset_ms")
        .and_then(Value::as_i64)
        .unwrap_or(0);
    let minimum_confidence = request
        .get("minimum_confidence")
        .and_then(Value::as_f64)
        .map(|value| value.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.0);
    let review_threshold = request
        .get("review_threshold")
        .and_then(Value::as_f64)
        .map(|value| value.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.55);
    let space_gap = request
        .get("space_gap")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let overwrite = request
        .get("overwrite")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let report = request
        .get("report")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(PathBuf::from);
    Ok(Options {
        source: PathBuf::from(source),
        output: output_path,
        format,
        mode,
        language,
        track_language,
        offset_ms,
        minimum_confidence,
        review_threshold,
        space_gap,
        workers: worker_count(request),
        overwrite,
        report,
    })
}

/// The number of workers to read the frames with.
///
/// A count the caller asked for is used as it was given. Without one, every
/// core of the machine is used.
fn worker_count(request: &Value) -> usize {
    match request.get("workers").and_then(Value::as_u64) {
        Some(count) if count > 0 => count as usize,
        _ => std::thread::available_parallelism()
            .map(|cores| cores.get())
            .unwrap_or(1),
    }
}

/// One letter the recognizer read.
#[derive(Clone, Debug)]
struct Letter {
    /// The character the letter was read as.
    ch: char,
    /// How well the letter fits, from nothing to one.
    score: f32,
    /// How far the letter stands from the one behind it.
    margin: f32,
    /// The letters the matcher held in reserve.
    candidates: Vec<font::Candidate>,
}

/// One word the recognizer read.
#[derive(Clone, Debug)]
pub struct ReadWord {
    /// The text of the word.
    pub text: String,
    /// How well the word was read, from nothing to one.
    pub confidence: f32,
    /// Whether the word was repaired from the word list.
    pub repaired: bool,
}

/// One line the recognizer read.
#[derive(Clone, Debug)]
pub struct ReadLine {
    /// The text of the line.
    pub text: String,
    /// How well the line was read, from nothing to one.
    pub confidence: f32,
    /// The words of the line.
    pub words: Vec<ReadWord>,
}

/// One subtitle the recognizer read.
#[derive(Clone, Debug)]
pub struct ReadCue {
    /// The time the cue appears, in milliseconds.
    pub start_ms: u64,
    /// The time the cue goes away, in milliseconds.
    pub end_ms: u64,
    /// Whether the cue is a forced subtitle.
    pub forced: bool,
    /// How well the cue was read, from nothing to one.
    pub confidence: f32,
    /// The lines of the cue.
    pub lines: Vec<ReadLine>,
}

impl ReadCue {
    /// The text of the cue.
    fn text(&self) -> String {
        self.lines
            .iter()
            .map(|line| line.text.clone())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Read the frames of a source with the workers the request asked for.
fn recognise(
    source: &Source,
    templates: &[font::Template],
    profile: &language::Profile,
    options: &Options,
) -> Vec<Option<ReadCue>> {
    let frames = &source.frames;
    if frames.is_empty() {
        return Vec::new();
    }
    let workers = options.workers.max(1).min(frames.len());
    if workers == 1 {
        return frames
            .iter()
            .map(|frame| read_frame(frame, templates, profile, options))
            .collect();
    }
    let next = AtomicUsize::new(0);
    let found: Mutex<Vec<Option<ReadCue>>> = Mutex::new((0..frames.len()).map(|_| None).collect());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= frames.len() {
                    break;
                }
                let cue = read_frame(&frames[index], templates, profile, options);
                let mut guard = found.lock().expect("the reading workers share their findings");
                guard[index] = cue;
            });
        }
    });
    found.into_inner().expect("the reading workers share their findings")
}

/// Read one frame of image subtitles.
fn read_frame(
    frame: &Frame,
    templates: &[font::Template],
    profile: &language::Profile,
    options: &Options,
) -> Option<ReadCue> {
    if frame.width == 0 || frame.height == 0 || frame.ink.len() < frame.width * frame.height {
        return None;
    }
    let mask = layout::mask_from_ink(
        frame.ink.clone(),
        frame.codes.clone(),
        frame.width,
        frame.height,
    );
    let lines = layout::segment(&mask, options.space_gap);
    let mut read_lines = Vec::new();
    for line in &lines {
        if let Some(read) = read_line(line, templates, profile, options) {
            read_lines.push(read);
        }
    }
    if read_lines.is_empty() {
        return None;
    }
    let confidence = read_lines
        .iter()
        .map(|line| line.confidence)
        .fold(1.0f32, f32::min);
    Some(ReadCue {
        start_ms: frame.start_ms,
        end_ms: frame.end_ms,
        forced: frame.forced,
        confidence,
        lines: read_lines,
    })
}

/// Read one line of a frame.
fn read_line(
    line: &layout::Line,
    templates: &[font::Template],
    profile: &language::Profile,
    options: &Options,
) -> Option<ReadLine> {
    let (cap_height, x_height, baseline) = layout::line_metrics(line);
    let mut words = Vec::new();
    for word in &line.words {
        if let Some(read) = read_word(
            word,
            cap_height,
            x_height,
            baseline,
            templates,
            profile,
            options,
        ) {
            words.push(read);
        }
    }
    if words.is_empty() {
        return None;
    }
    let text = words
        .iter()
        .map(|word| word.text.clone())
        .collect::<Vec<_>>()
        .join(" ");
    let confidence = words
        .iter()
        .map(|word| word.confidence)
        .fold(1.0f32, f32::min);
    Some(ReadLine {
        text,
        confidence,
        words,
    })
}

/// Read one word of a line.
fn read_word(
    word: &layout::Word,
    cap_height: usize,
    x_height: usize,
    baseline: usize,
    templates: &[font::Template],
    profile: &language::Profile,
    options: &Options,
) -> Option<ReadWord> {
    let mut letters: Vec<Letter> = Vec::new();
    for glyph in &word.glyphs {
        let filled = layout::glyph_fill(glyph);
        let class = layout::classify(&filled, cap_height, x_height, baseline);
        let observed = font::ObservedGlyph {
            grid: filled.grid.clone(),
            width: filled.width(),
            height: filled.height(),
            stroke: filled.stroke,
            class,
        };
        let matched = font::match_glyph(&observed, templates);
        letters.push(Letter {
            ch: matched.ch,
            score: matched.score,
            margin: matched.margin,
            candidates: matched.candidates,
        });
    }
    if letters.is_empty() {
        return None;
    }
    let text: String = letters.iter().map(|letter| letter.ch).collect();
    let confidence = letters.iter().map(|letter| letter.score).sum::<f32>() / letters.len() as f32;
    let (text, confidence, repaired) = repair(&text, confidence, &letters, profile, options);
    Some(ReadWord {
        text,
        confidence,
        repaired,
    })
}

/// Look at a word that was read with low confidence once more.
///
/// A word that the language's word list does not hold is looked at again: a
/// single letter is changed to each of the letters the matcher held in
/// reserve, and the change that makes a word of the list is taken. A word
/// that is read well is left as it was read.
fn repair(
    text: &str,
    confidence: f32,
    letters: &[Letter],
    profile: &language::Profile,
    options: &Options,
) -> (String, f32, bool) {
    if confidence >= options.review_threshold {
        return (text.to_string(), confidence, false);
    }
    let lower = text.to_lowercase();
    if language::in_lexicon(profile.lexicon, &lower) {
        return (text.to_string(), confidence, false);
    }
    let mut best: Option<(String, f32)> = None;
    // The letter the matcher was least sure about is the likeliest mistake,
    // so it is the first to be tried.
    let mut order: Vec<usize> = (0..letters.len()).collect();
    order.sort_by(|left, right| letters[*left].margin.total_cmp(&letters[*right].margin));
    for index in order {
        let letter = &letters[index];
        for candidate in &letter.candidates {
            if candidate.ch == letter.ch {
                continue;
            }
            let mut attempt: Vec<char> = letters.iter().map(|held| held.ch).collect();
            attempt[index] = candidate.ch;
            let attempt: String = attempt.into_iter().collect();
            if !language::in_lexicon(profile.lexicon, &attempt.to_lowercase()) {
                continue;
            }
            let total: f32 = letters.iter().map(|held| held.score).sum::<f32>() - letter.score
                + candidate.score;
            let score = total / letters.len() as f32;
            let better = best.as_ref().map_or(true, |(_, held)| score > *held);
            if better {
                best = Some((attempt, score));
            }
        }
    }
    match best {
        Some((text, score)) => (text, score, true),
        None => (text.to_string(), confidence, false),
    }
}

/// What the operation did, as it is written in a report.
#[derive(Clone, Debug)]
pub struct Report {
    /// The file the subtitles were read from.
    pub source: PathBuf,
    /// The file that was written.
    pub output: PathBuf,
    /// The kind of source that was read.
    pub kind: String,
    /// The language the text was read in.
    pub language: String,
    /// The number of frames that were read.
    pub frames: usize,
    /// The number of subtitles that were read.
    pub cues: usize,
    /// The number of words that were read.
    pub words: usize,
    /// The number of words that were repaired.
    pub repaired: usize,
    /// How well the subtitles were read, from nothing to one.
    pub confidence: f32,
    /// The subtitles that are held for review.
    pub review: Vec<ReadCue>,
    /// The number of workers the frames were read with.
    pub workers: usize,
    /// What was done with the original subtitles.
    pub mode: String,
    /// The format of the text.
    pub format: String,
}

impl Report {
    /// The report as it is handed back.
    pub fn to_json(&self) -> Value {
        let review: Vec<Value> = self
            .review
            .iter()
            .map(|cue| {
                json!({
                    "start_ms": cue.start_ms,
                    "end_ms": cue.end_ms,
                    "text": cue.text(),
                    "confidence": cue.confidence,
                    "forced": cue.forced,
                })
            })
            .collect();
        json!({
            "source": self.source.display().to_string(),
            "output": self.output.display().to_string(),
            "kind": self.kind,
            "language": self.language,
            "format": self.format,
            "mode": self.mode,
            "frames": self.frames,
            "cues": self.cues,
            "words": self.words,
            "repaired": self.repaired,
            "confidence": self.confidence,
            "workers": self.workers,
            "review": review,
            "summary": format!(
                "{} subtitles from {} frames   ·   confidence {:.0}%   ·   {} words repaired",
                self.cues, self.frames, self.confidence * 100.0, self.repaired
            ),
        })
    }
}

/// Run the operation for a request.
pub fn operation(request: &Value) -> Result<Value, String> {
    let options = options_from_request(request)?;
    let report = run(&options)?;
    Ok(report.to_json())
}

/// Read the subtitles of a file and write what was read.
pub fn run(options: &Options) -> Result<Report, String> {
    if !options.source.is_file() {
        return Err(format!(
            "{OPERATION_NAME}: {} does not exist",
            options.source.display()
        ));
    }
    if options.output.exists() && !options.overwrite {
        return Err(format!(
            "{OPERATION_NAME}: {} is already there",
            options.output.display()
        ));
    }
    let profile = language::profile(&options.language).ok_or_else(|| {
        format!(
            "{OPERATION_NAME}: unknown language {}; expected one of {}",
            options.language,
            language::tags().join(", ")
        )
    })?;
    let source = sources::read(&options.source)?;
    if source.frames.is_empty() {
        return Err(format!(
            "{OPERATION_NAME}: {} holds no image subtitles",
            options.source.display()
        ));
    }
    let templates = font::templates_for(profile.script);
    let read = recognise(&source, &templates, &profile, options);
    let mut cues: Vec<ReadCue> = read.into_iter().flatten().collect();
    cues.sort_by_key(|cue| cue.start_ms);
    for cue in &mut cues {
        cue.start_ms = shift(cue.start_ms, options.offset_ms);
        cue.end_ms = shift(cue.end_ms, options.offset_ms).max(cue.start_ms + 1);
    }
    let words: usize = cues.iter().map(|cue| cue.lines.iter().map(|line| line.words.len()).sum::<usize>()).sum();
    let repaired: usize = cues
        .iter()
        .flat_map(|cue| cue.lines.iter())
        .flat_map(|line| line.words.iter())
        .filter(|word| word.repaired)
        .count();
    let confidence = if cues.is_empty() {
        0.0
    } else {
        cues.iter().map(|cue| cue.confidence).sum::<f32>() / cues.len() as f32
    };
    let review: Vec<ReadCue> = cues
        .iter()
        .filter(|cue| cue.confidence < options.minimum_confidence)
        .cloned()
        .collect();

    write_output(options, &source, &cues)?;

    let report = Report {
        source: options.source.clone(),
        output: options.output.clone(),
        kind: source.kind.name().to_string(),
        language: profile.tag.clone(),
        frames: source.frames.len(),
        cues: cues.len(),
        words,
        repaired,
        confidence,
        review,
        workers: options.workers,
        mode: options.mode.name().to_string(),
        format: options.format.name().to_string(),
    };
    if let Some(path) = &options.report {
        let text = serde_json::to_string_pretty(&report.to_json())
            .map_err(|error| format!("Cannot write the report: {error}"))?;
        std::fs::write(path, text)
            .map_err(|error| format!("Cannot write {}: {error}", path.display()))?;
    }
    Ok(report)
}

/// Move a time by the offset the request asked for.
fn shift(time: u64, offset_ms: i64) -> u64 {
    if offset_ms >= 0 {
        time.saturating_add(offset_ms as u64)
    } else {
        time.saturating_sub(offset_ms.unsigned_abs())
    }
}

/// Write the subtitles that were read.
fn write_output(options: &Options, source: &Source, cues: &[ReadCue]) -> Result<(), String> {
    match options.mode {
        Mode::Keep => {
            if !options.writes_movie() {
                return Err(format!(
                    "{OPERATION_NAME}: keeping the original subtitles needs a movie to write them into"
                ));
            }
        }
        Mode::Convert | Mode::Both => {}
    }
    if options.writes_movie() {
        return write_movie(options, source, cues);
    }
    if options.mode == Mode::Keep {
        return Ok(());
    }
    if options.format == TextFormat::Tx3g {
        return Err(format!(
            "{OPERATION_NAME}: the timed-text format goes into a movie, not into a text file"
        ));
    }
    let plain: Vec<Cue> = cues
        .iter()
        .map(|cue| Cue {
            start_ms: cue.start_ms,
            end_ms: cue.end_ms,
            text: cue.text(),
        })
        .collect();
    let text = match options.format {
        TextFormat::SubRip => srt_render(&plain),
        TextFormat::WebVtt => vtt_render(&plain),
        TextFormat::Tx3g => unreachable!("the timed-text format is refused above"),
    };
    if let Some(parent) = options.output.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    std::fs::write(&options.output, text)
        .map_err(|error| format!("Cannot write {}: {error}", options.output.display()))
}

/// Write the subtitles that were read into a movie.
fn write_movie(options: &Options, source: &Source, cues: &[ReadCue]) -> Result<(), String> {
    if options.source == options.output {
        return Err(format!(
            "{OPERATION_NAME}: the movie cannot be written over the file it is read from"
        ));
    }
    let mut tracks: Vec<SubtitleTrack> = Vec::new();
    if options.mode != Mode::Convert {
        let samples: Vec<SubtitleSample> = source
            .frames
            .iter()
            .filter(|frame| !frame.packet.is_empty())
            .map(|frame| SubtitleSample {
                pts_ms: frame.start_ms,
                duration_ms: frame.end_ms.saturating_sub(frame.start_ms).max(1),
                data: frame.packet.clone(),
            })
            .collect();
        if !samples.is_empty() {
            tracks.push(SubtitleTrack {
                name: "Original subtitles".to_string(),
                language: language_bytes(&options.track_language),
                width: 720,
                height: 480,
                palette_yuv: [0u8; 64],
                enabled: true,
                format: mux::SubtitleFormat::VobSub,
                samples,
            });
        }
    }
    if options.mode != Mode::Keep && !cues.is_empty() {
        let plain: Vec<Cue> = cues
            .iter()
            .map(|cue| Cue {
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                text: cue.text(),
            })
            .collect();
        let style = Tx3gStyleRecord {
            style_flags: 0,
            text_color: 0x00ff_ffff,
            font_size: 0,
        };
        let box_record = Tx3gBoxRecord {
            top: 0,
            left: 0,
            bottom: 0,
            right: 0,
        };
        let rendered = tx3g_render_cues(&plain, &style, &box_record);
        let samples: Vec<SubtitleSample> = plain
            .iter()
            .zip(rendered)
            .map(|(cue, data)| SubtitleSample {
                pts_ms: cue.start_ms,
                duration_ms: cue.end_ms.saturating_sub(cue.start_ms).max(1),
                data,
            })
            .collect();
        tracks.push(SubtitleTrack {
            name: "Recognised subtitles".to_string(),
            language: language_bytes(&options.language),
            width: 720,
            height: 480,
            palette_yuv: [0u8; 64],
            enabled: true,
            format: mux::SubtitleFormat::Tx3g,
            samples,
        });
    }
    let request = MuxRequest {
        video: &options.source,
        audio: Vec::new(),
        subtitles: tracks,
        chapters: Vec::new(),
        tags: MediaTags::default(),
        output: &options.output,
        audio_lead_ms: 0,
        audio_name: "",
        audio_language: *b"und",
        timing: Vec::new(),
        replace_sound: false,
    };
    mux::mux_delivery(&request)
        .map(|_| ())
        .map_err(|error| format!("{OPERATION_NAME}: cannot write the movie: {error}"))
}

/// The three letters of a language tag.
fn language_bytes(tag: &str) -> [u8; 3] {
    let mut bytes = [b'u'; 3];
    for (index, letter) in tag.bytes().take(3).enumerate() {
        if letter.is_ascii_alphabetic() {
            bytes[index] = letter.to_ascii_lowercase();
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_without_a_source_is_refused() {
        let error = options_from_request(&json!({})).unwrap_err();
        assert!(error.contains("needs a source"));
    }

    #[test]
    fn a_request_without_an_output_is_refused() {
        let error = options_from_request(&json!({"source": "a.sup"})).unwrap_err();
        assert!(error.contains("needs an output"));
    }

    #[test]
    fn the_format_follows_the_output_when_the_request_is_silent() {
        let options = options_from_request(&json!({"source": "a.sup", "output": "a.vtt"})).unwrap();
        assert_eq!(options.format, TextFormat::WebVtt);
        let options = options_from_request(&json!({"source": "a.sup", "output": "a.mp4"})).unwrap();
        assert_eq!(options.format, TextFormat::Tx3g);
    }

    #[test]
    fn an_unknown_format_is_refused() {
        let error = options_from_request(&json!({
            "source": "a.sup",
            "output": "a.srt",
            "format": "ass"
        }))
        .unwrap_err();
        assert!(error.contains("unknown"));
    }

    #[test]
    fn the_workers_follow_the_request() {
        let options = options_from_request(&json!({
            "source": "a.sup",
            "output": "a.srt",
            "workers": 3
        }))
        .unwrap();
        assert_eq!(options.workers, 3);
    }

    #[test]
    fn every_core_is_used_when_no_count_is_given() {
        let options = options_from_request(&json!({"source": "a.sup", "output": "a.srt"})).unwrap();
        let cores = std::thread::available_parallelism()
            .map(|cores| cores.get())
            .unwrap_or(1);
        assert_eq!(options.workers, cores);
    }

    #[test]
    fn a_time_is_moved_by_the_offset() {
        assert_eq!(shift(1_000, 250), 1_250);
        assert_eq!(shift(1_000, -250), 750);
        assert_eq!(shift(100, -1_000), 0);
    }

    #[test]
    fn a_language_tag_becomes_three_letters() {
        assert_eq!(language_bytes("eng"), *b"eng");
        assert_eq!(language_bytes(""), *b"uuu");
    }
}
