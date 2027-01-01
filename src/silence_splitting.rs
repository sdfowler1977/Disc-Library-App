//! Source-clock silence measurement, edge trim, playable segments and chapters.
mod detection;
mod movie;
mod publication;
mod wave;

use crate::audio_track_splitter::{
    audio_codecs::PcmTrack,
    stream::{self, InputFormat},
};
use crate::memory_budget::{self, BudgetLease};
use detection::{frames, scan, segments, Analysis, Span};
use serde::Deserialize;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

type R<T> = Result<T, String>;

#[derive(Deserialize)]
struct Options {
    threshold_db: f64,
    min_silence_ms: u64,
    min_segment_ms: u64,
    keep_silence_ms: u64,
    audio_track: usize,
    workers: usize,
}

fn io(e: std::io::Error) -> String {
    e.to_string()
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        Err("Silence splitting cancelled".into())
    } else {
        Ok(())
    }
}

fn scan_pcm(
    samples: &[f32],
    rate: u32,
    channels: usize,
    options: &Options,
    cancel: &AtomicBool,
) -> R<Analysis> {
    if channels == 0 || rate == 0 || samples.is_empty() || samples.len() % channels != 0 {
        return Err("Incomplete decoded audio".into());
    }
    scan(
        (samples.len() / channels) as u64,
        rate,
        options,
        cancel,
        |range, detector| {
            let selected = &samples[range.start as usize * channels..range.end as usize * channels];
            for frame in selected.chunks_exact(channels) {
                check(cancel)?;
                detector.frame(frame.iter().copied().map(f64::from))?;
            }
            Ok(())
        },
    )
}

enum Media {
    Wave(wave::Wave),
    Movie(movie::Movie),
    Audio(PcmTrack, BudgetLease),
}

fn extension(path: &Path) -> String {
    path.extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn movie_extension(source: &Path) -> Option<String> {
    let ext = extension(source);
    matches!(ext.as_str(), "mp4" | "mov" | "m4a" | "m4v" | "m4b").then_some(ext)
}

pub(crate) fn suggested_output(source: &Path, folder: PathBuf, action: &str) -> PathBuf {
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Recording");
    match action {
        "trim" => {
            let ext = movie_extension(source).unwrap_or_else(|| "wav".into());
            folder.join(format!("{stem}-trim.{ext}"))
        }
        "chapters" => folder.join(format!("{stem}.xml")),
        _ => folder,
    }
}

#[test]
fn silence_splitting_output_suggestions_follow_the_selected_action() {
    let folder = PathBuf::from("Recordings");
    let choose = |source: &str, action| suggested_output(Path::new(source), folder.clone(), action);
    assert_eq!(choose("Voice.mp3", "trim"), folder.join("Voice-trim.wav"));
    assert_eq!(choose("Video.MOV", "trim"), folder.join("Video-trim.mov"));
    assert_eq!(choose("Talk.mp4", "chapters"), folder.join("Talk.xml"));
    assert_eq!(choose("Music.wav", "split"), folder);
}

fn open(source: &Path, options: &Options, cancel: &AtomicBool) -> R<Media> {
    let mut file =
        File::open(source).map_err(|e| format!("Cannot open {}: {e}", source.display()))?;
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err("Expected a regular media file".into());
    }
    // Headerless MPEG audio requires a complete frame and the next sync.
    let mut probe = BufReader::new(&mut file);
    let format =
        stream::detect_format(probe.fill_buf().map_err(io)?).ok_or("Unrecognized media input")?;
    drop(probe);
    if format == InputFormat::Mp4 {
        return movie::Movie::open(source, options.audio_track, meta.len()).map(Media::Movie);
    }
    if options.audio_track != 1 {
        return Err("No such audio track in this source".into());
    }
    if format == InputFormat::Wav {
        return wave::Wave::parse(&mut file).map(Media::Wave);
    }
    if format == InputFormat::Mkv {
        let tracks = crate::media_pipeline::mkv::read_mkv_metadata(source)?.tracks;
        if tracks.len() != 1 || tracks[0].track_type != 2 {
            return Err("Use a finalized MP4 or MOV for multi-track media".into());
        }
    }
    // Only audio-only inputs reach the whole-stream codec interface.
    let mut lease = BudgetLease::reserve("silence audio", meta.len(), false)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(usize::try_from(meta.len()).map_err(|_| "Input too large")?)
        .map_err(|e| e.to_string())?;
    file.rewind().map_err(io)?;
    file.read_to_end(&mut bytes).map_err(io)?;
    check(cancel)?;
    let track = stream::decode_input_with_workers(format, &bytes, source, options.workers)?;
    drop(bytes);
    lease.resize("silence audio", track.samples.capacity() as u64 * 4, false)?;
    Ok(Media::Audio(track, lease))
}

fn timing(span: &Span, rate: u32) -> Value {
    let ms = |n| (u128::from(n) * 1000 / u128::from(rate)) as u64;
    json!({"start_frame":span.start,"end_frame":span.end,"frames":span.end-span.start,
        "start_ms":ms(span.start),"end_ms":ms(span.end),"duration_ms":ms(span.end-span.start)})
}

fn timestamp(frame: u64, rate: u32) -> String {
    let ns = (u128::from(frame) * 1_000_000_000 + u128::from(rate / 2)) / u128::from(rate);
    let seconds = ns / 1_000_000_000;
    format!(
        "{:02}:{:02}:{:02}.{:09}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60,
        ns % 1_000_000_000
    )
}

fn chapters(
    file: &mut File,
    xml: bool,
    spans: &[Span],
    rate: u32,
    rows: &[Value],
    cancel: &AtomicBool,
) -> R<()> {
    if !xml {
        let document = json!({"sample_rate":rate,"chapters":rows});
        return serde_json::to_writer_pretty(file, &document).map_err(|e| e.to_string());
    }
    writeln!(
        file,
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Chapters><EditionEntry><EditionFlagOrdered>1</EditionFlagOrdered>"
    )
    .map_err(io)?;
    for (i, span) in spans.iter().enumerate() {
        check(cancel)?;
        writeln!(file, "  <ChapterAtom><ChapterUID>{0}</ChapterUID><ChapterTimeStart>{1}</ChapterTimeStart><ChapterTimeEnd>{2}</ChapterTimeEnd><ChapterDisplay><ChapterString>Chapter {0}</ChapterString><ChapterLanguage>und</ChapterLanguage></ChapterDisplay></ChapterAtom>",
            i+1, timestamp(span.start,rate), timestamp(span.end,rate)).map_err(io)?;
    }
    writeln!(file, "</EditionEntry></Chapters>").map_err(io)
}

pub(crate) fn operation(input: &Value, stop: Option<&AtomicBool>) -> R<Value> {
    let token = crate::net::operation_token();
    let local = AtomicBool::new(false);
    let cancel = stop.or(token.as_deref()).unwrap_or(&local);
    check(cancel)?;
    crate::engine_cli::sync_memory_budget_settings()?;
    let limits = memory_budget::shared_system_policy().runtime_limits();
    let mut options: Options = serde_json::from_value(input.clone()).map_err(|e| e.to_string())?;
    if options.workers == 0 {
        options.workers = limits.cpu_cores;
    }
    if options.threshold_db > 0.0
        || !options.threshold_db.is_finite()
        || options.min_silence_ms == 0
        || options.audio_track == 0
    {
        return Err("Expected a nonpositive dBFS threshold, positive minimum silence and a track starting at 1".into());
    }
    let action = input["action"].as_str().unwrap_or("analyze");
    let path = |key: &str| {
        input[key]
            .as_str()
            .filter(|s| !s.trim().is_empty())
            .map(Path::new)
            .ok_or_else(|| format!("Provide a {key} path"))
    };
    let source = path("source")?;
    let output = match action {
        "analyze" if input.get("output").is_some() || input.get("overwrite").is_some() => {
            return Err("Analysis does not write output".into())
        }
        "analyze" => None,
        "split" | "trim" | "chapters" => Some(path("output")?),
        _ => return Err("Unknown silence splitting action".into()),
    };
    let media = open(source, &options, cancel)?;
    let chunk = limits.io_chunk_bytes;
    let (rate, channels, count, geometry, ext, analysis) = match &media {
        Media::Wave(w) => {
            let gaps = scan(w.frames, w.rate, &options, cancel, |span, d| {
                w.analyze(source, span, chunk, cancel, d)
            })?;
            (w.rate, w.channels, w.frames, None, "wav".into(), gaps)
        }
        Media::Movie(m) => {
            let ext = movie_extension(source).unwrap_or_else(|| "mp4".into());
            (
                m.rate,
                m.channels,
                m.frames,
                m.geometry,
                ext,
                m.analyze(source, &options, cancel)?,
            )
        }
        Media::Audio(a, _lease) => (
            a.sample_rate,
            a.channels,
            a.frames() as u64,
            None,
            "wav".into(),
            scan_pcm(&a.samples, a.sample_rate, a.channels, &options, cancel)?,
        ),
    };
    check(cancel)?;
    let gaps = analysis.gaps;
    let cuts = match &media {
        Media::Movie(m) => m.cut_gaps(&gaps),
        _ => &gaps,
    };
    let spans = if analysis.audible {
        segments(
            count,
            cuts,
            frames(options.keep_silence_ms, rate, false),
            frames(options.min_segment_ms, rate, true),
            action == "trim",
        )
    } else {
        Vec::new()
    };
    let mut rows: Vec<_> = spans
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let mut row = timing(s, rate);
            row["index"] = json!(i + 1);
            row["label"] = json!(format!("Chapter {}", i + 1));
            row
        })
        .collect();
    let mut files: Vec<PathBuf> = Vec::new();
    if let Some(output) = output {
        if spans.is_empty() {
            return Err("No audible segment meets the minimum duration".into());
        }
        let suffix = extension(output);
        match action {
            "chapters" if !matches!(suffix.as_str(), "json" | "xml") => {
                return Err("Choose .xml or .json for chapters".into())
            }
            "trim" if suffix != ext => return Err(format!("Use .{ext} for the trimmed output")),
            "split" => {
                for (i, row) in rows.iter_mut().enumerate() {
                    let file = output.join(format!("track-{:03}.{ext}", i + 1));
                    row["path"] = json!(file);
                    files.push(file);
                }
            }
            _ => files.push(output.to_owned()),
        }
        let overwrite = input["overwrite"].as_bool().unwrap_or(false);
        publication::publish(
            source,
            &files,
            overwrite,
            || check(cancel),
            |index, temp, mut file| {
                if action == "chapters" {
                    return chapters(&mut file, suffix == "xml", &spans, rate, &rows, cancel);
                }
                let span = spans[index].clone();
                match &media {
                    Media::Wave(w) => w.write(source, &mut file, span, chunk, cancel),
                    Media::Movie(m) => m.write(source, temp, file, &span, cancel),
                    Media::Audio(a, _) => wave::decoded(
                        &mut file,
                        rate,
                        channels,
                        &a.samples[span.start as usize * channels..span.end as usize * channels],
                        cancel,
                    ),
                }
            },
        )?;
    }
    Ok(json!({
        "operation":"silence_splitting","action":action,"source":source,"output":output,"files":files,
        "sample_rate":rate,"channels":channels,"audio_track":options.audio_track,"source_frames":count,
        "width":geometry.map(|g|g.0),"height":geometry.map(|g|g.1),"media_extension":ext,
        "threshold_db":options.threshold_db,"min_silence_ms":options.min_silence_ms,
        "min_segment_ms":options.min_segment_ms,"keep_silence_ms":options.keep_silence_ms,
        "workers":options.workers,"silences":gaps.iter().map(|s|timing(s,rate)).collect::<Vec<_>>(),
        "segment_count":spans.len(),"segments":rows,
    }))
}
