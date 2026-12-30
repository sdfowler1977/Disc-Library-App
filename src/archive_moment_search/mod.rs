//! Local time-aligned media index. Sources are opened only for reading.
//! A snapshot belongs to the selected directory and contains one indexing scope.
mod cache;
mod media;
mod query;
mod speech;
#[cfg(test)]
mod tests;
mod vision;

use crate::{
    library_catalog::{Catalog, Config},
    memory_budget::{self, ResourceMode},
};
use disc_library::media_pipeline::{
    compute::{parallel_map_workers, ComputeTopology},
    types::MemoryPolicy,
};
pub use media::{audio_only, audio_track, jump};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

type R<T> = Result<T, String>;

pub struct Options {
    pub visual: bool,
    pub ocr: bool,
    pub speech: bool,
    pub captions: bool,
    pub interval: u64,
    pub threshold: f64,
    pub visual_confidence: f64,
    pub ocr_confidence: f64,
    pub ocr_language: String,
    pub language_confidence: f64,
    pub speech_confidence: f64,
    pub pause: u64,
    pub workers: usize,
    pub recursive: bool,
    pub extensions: Vec<String>,
    pub start: u64,
    pub end: u64,
    pub gap: u64,
    pub order: String,
    pub limit: usize,
    pub offset: usize,
    pub vocabulary: Option<PathBuf>,
}

pub struct Request {
    pub action: String,
    pub query: String,
    pub directory: PathBuf,
    pub root: Option<PathBuf>,
    pub source: Option<PathBuf>,
    pub options: Options,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Event {
    pub start: u64,
    pub end: u64,
    pub channel: String,
    pub origin: String,
    pub text: String,
    pub confidence: f64,
}

impl Event {
    fn new(
        start: u64,
        end: u64,
        channel: &str,
        origin: &str,
        text: String,
        confidence: f64,
    ) -> Self {
        Self {
            start,
            end,
            channel: channel.into(),
            origin: origin.into(),
            text,
            confidence,
        }
    }
}

#[derive(Debug, PartialEq)]
struct Document {
    stamp: String,
    analysis: String,
    captions: bool,
    duration: u64,
    events: Vec<Event>,
}

#[derive(Debug, PartialEq)]
pub struct Hit {
    pub path: String,
    pub duration: u64,
    pub start: u64,
    pub end: u64,
    pub score: f64,
    pub events: Vec<Event>,
}

pub struct Report {
    pub index: PathBuf,
    pub sources: usize,
    pub analyzed: usize,
    pub counts: [usize; 3],
    pub workers: usize,
    pub active: usize,
    pub total: usize,
    pub hits: Vec<Hit>,
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
        Err("Moment search cancelled".into())
    } else {
        Ok(())
    }
}

fn extension(p: &Path) -> String {
    p.extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn file_path(path: &Path) -> R<String> {
    let p = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if !p.is_file() {
        return Err(format!("Expected a media file at {}", p.display()));
    }
    p.into_os_string()
        .into_string()
        .map_err(|_| "Media path is not valid Unicode".into())
}

fn walk(
    root: &Path,
    recursive: bool,
    accept: impl Fn(&Path) -> bool,
    cancel: &AtomicBool,
) -> R<Vec<PathBuf>> {
    let mut paths = vec![];
    let mut dirs = vec![root.to_owned()];
    while let Some(dir) = dirs.pop() {
        check(cancel)?;
        for entry in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            check(cancel)?;
            let entry = entry.map_err(|e| e.to_string())?;
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if kind.is_dir() && recursive {
                dirs.push(entry.path());
            } else if kind.is_file() && accept(&entry.path()) {
                paths.push(entry.path());
            }
        }
    }
    paths.sort();
    Ok(paths)
}

fn paths(
    req: &Request,
    config: &Config,
    cache: &cache::Library,
    cancel: &AtomicBool,
) -> R<Vec<String>> {
    let opts = &req.options;
    if let Some(path) = &req.source {
        return Ok(vec![file_path(path)?]);
    }
    let accepted = |p: &Path| {
        if opts.extensions.is_empty() {
            crate::library_catalog::is_media(p, &config.scan)
        } else {
            disc_library::media_organizer::is_media_with(p, &opts.extensions)
        }
    };
    let selection = if let Some(root) = &req.root {
        walk(root, opts.recursive, accepted, cancel)?
    } else if req.action == "search" && !cache.is_empty() {
        return Ok(cache
            .keys()
            .filter(|p| opts.extensions.is_empty() || accepted(Path::new(p)))
            .cloned()
            .collect());
    } else {
        Catalog::open(&config.catalog_dir)?
            .entries()
            .values()
            .map(|e| PathBuf::from(&e.path))
            .filter(|p| opts.extensions.is_empty() || accepted(p))
            .collect()
    };
    let mut selected = selection
        .iter()
        .map(|p| file_path(p))
        .collect::<R<Vec<_>>>()?;
    selected.sort();
    selected.dedup();
    Ok(selected)
}

fn stamp(path: &Path) -> R<String> {
    let m = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !m.is_file() || m.len() == 0 {
        return Err(format!("Missing or empty media at {}", path.display()));
    }
    let modified = m.modified().map_err(|e| e.to_string())?;
    let mut key = format!("{:?} {} {modified:?}", path, m.len());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        key.push_str(&format!(
            " {} {} {} {}",
            m.dev(),
            m.ino(),
            m.ctime(),
            m.ctime_nsec()
        ));
    }
    Ok(key)
}

fn input_key(path: &Path, captions: bool) -> R<(String, Vec<PathBuf>)> {
    let sidecars = if captions {
        speech::sidecars(path)
    } else {
        vec![]
    };
    let mut key = stamp(path)?;
    for p in &sidecars {
        key.push_str(&stamp(p)?);
    }
    Ok((key, sidecars))
}

impl Options {
    fn accepts(&self, event: &Event) -> bool {
        match event.channel.as_str() {
            "visual" => self.visual,
            "ocr" => self.ocr,
            "speech" => {
                self.speech
                    && (self.captions || !matches!(event.origin.as_str(), "sidecar" | "embedded"))
            }
            _ => false,
        }
    }
}

fn example_files(opts: &Options, cancel: &AtomicBool) -> R<Vec<PathBuf>> {
    let Some(dir) = opts
        .vocabulary
        .as_ref()
        .filter(|_| opts.speech || opts.visual)
    else {
        return Ok(vec![]);
    };
    let files = walk(
        dir,
        false,
        |p| {
            let ext = extension(p);
            opts.speech && ext == "wav"
                || opts.visual
                    && matches!(
                        ext.as_str(),
                        "png"
                            | "pam"
                            | "ppm"
                            | "pgm"
                            | "pbm"
                            | "pfm"
                            | "bmp"
                            | "jpg"
                            | "jpeg"
                            | "tif"
                            | "tiff"
                            | "tga"
                            | "qoi"
                            | "gif"
                            | "dpx"
                            | "webp"
                    )
        },
        cancel,
    )?;
    if files.is_empty() {
        return Err("No still images or WAV examples for the selected channels".into());
    }
    Ok(files)
}

fn analysis_key(opts: &Options, examples: &[PathBuf]) -> R<String> {
    Ok(format!(
        "{:?} {:?} {:?}",
        (opts.visual, opts.ocr, opts.speech, opts.captions),
        (
            &opts.ocr_language,
            opts.interval,
            opts.threshold,
            opts.visual_confidence,
            opts.ocr_confidence,
            opts.speech_confidence,
            opts.language_confidence,
            opts.pause
        ),
        examples.iter().map(|p| stamp(p)).collect::<R<Vec<_>>>()?
    ))
}

struct Schedule {
    topology: ComputeTopology,
    workers: usize,
    explicit: bool,
    peak: AtomicUsize,
}
impl Schedule {
    fn new(requested: usize) -> Self {
        let mode = memory_budget::effective_config().mode;
        let topology = ComputeTopology::discover(
            match mode {
                ResourceMode::Standard => MemoryPolicy::Standard,
                ResourceMode::Performance => MemoryPolicy::Performance,
                ResourceMode::Yolo => MemoryPolicy::Yolo,
            },
            false,
        );
        let workers = if requested == 0 {
            memory_budget::auto_parallel_encodes(mode, topology.cpu_cores)
        } else {
            requested
        };
        Self {
            topology,
            workers,
            explicit: requested != 0,
            peak: AtomicUsize::new(0),
        }
    }
    fn map<T: Sync, V: Send>(&self, items: &[T], f: impl Fn(&T) -> R<V> + Sync) -> R<Vec<V>> {
        let budget = memory_budget::effective_config();
        let (values, receipt) = parallel_map_workers(
            &self.topology,
            "archive_moment_search",
            self.workers,
            self.explicit,
            items,
            |item| {
                let _guard = memory_budget::enter_local_config(budget);
                f(item)
            },
        );
        self.peak
            .fetch_max(receipt.threads as usize, Ordering::Relaxed);
        values.into_iter().collect()
    }
}

pub fn run(req: &Request, config: &Config, cancel: &AtomicBool) -> R<Report> {
    check(cancel)?;
    let opts = &req.options;
    if req.source.is_some() && req.root.is_some() {
        return Err("Choose either source or root".into());
    }
    if !opts.speech && !opts.visual && !opts.ocr {
        return Err("Choose visual scenes, OCR or speech".into());
    }
    if opts.end != 0 && opts.end <= opts.start {
        return Err("end_ms must be after start_ms or zero".into());
    }
    let query = match req.action.as_str() {
        "search" => Some(query::Query::parse(&req.query)?),
        "index" | "reindex" => None,
        _ => return Err("Invalid moment search action".into()),
    };
    let schedule = Schedule::new(opts.workers);
    let index = req.directory.join(cache::FILE);
    // Readers can use a stable, atomically published snapshot even during a
    // long refresh. Only a writer needs access to the lock file.
    let reader = query.is_some() && req.root.is_none() && req.source.is_none() && index.is_file();
    let _lock = if reader {
        None
    } else {
        Some(cache::writer(&req.directory)?)
    };
    let mut old = cache::load(&index, req.action == "reindex", cancel)?;
    if reader && old.is_empty() {
        return Err("The selected moment index is no longer available".into());
    }
    let selected = paths(req, config, &old, cancel)?;
    if selected.is_empty() {
        return Err(
            "No media in this scope. Select a source, a library root or a populated catalog."
                .into(),
        );
    }
    // With no new selection, search the stored observations. In particular,
    // filtering a channel must not rewrite the index or require the user to
    // supply their speech examples again. Validate the underlying media.
    let snapshot = query.is_some() && !old.is_empty() && req.root.is_none() && req.source.is_none();
    let (examples, analysis) = if snapshot {
        (Vec::new(), String::new())
    } else {
        let files = example_files(opts, cancel)?;
        let key = analysis_key(opts, &files)?;
        (files, key)
    };
    let keys = schedule.map(&selected, |path| {
        check(cancel)?;
        let captions = if snapshot {
            old[path].captions
        } else {
            opts.speech && opts.captions
        };
        let key = input_key(Path::new(path), captions)?;
        if snapshot && old[path].stamp != key.0 {
            return Err(format!(
                "Media or transcripts changed. Refresh the selection containing {path}"
            ));
        }
        Ok(key)
    })?;
    let mut library = cache::Library::new();
    let mut pending = Vec::new();
    for (source, (key, captions)) in selected.iter().zip(keys) {
        if let Some(doc) = old.remove(source).filter(|doc| {
            snapshot || req.action != "reindex" && key == doc.stamp && analysis == doc.analysis
        }) {
            library.insert(source.clone(), doc);
        } else {
            pending.push((source, key, captions));
        }
    }
    if !pending.is_empty() {
        let (audio, images): (Vec<_>, Vec<_>) = examples
            .iter()
            .cloned()
            .partition(|p| extension(p) == "wav");
        let vocabulary = speech::examples(&audio, schedule.workers, cancel)?;
        let scenes = schedule.map(&images, |p| vision::example(p, cancel))?;
        let process =
            |(source, key, sidecars): &(&String, String, Vec<PathBuf>)| -> R<(String, Document)> {
                check(cancel)?;
                let file = Path::new(source);
                let mut doc = media::analyze(
                    file,
                    opts,
                    &schedule,
                    pending.len() == 1,
                    &vocabulary,
                    &scenes,
                    sidecars,
                    cancel,
                )
                .map_err(|e| format!("{source}: {e}"))?;
                doc.stamp = key.clone();
                doc.analysis = analysis.clone();
                Ok(((*source).clone(), doc))
            };
        if pending.len() == 1 {
            let (path, doc) = process(&pending[0])?;
            library.insert(path, doc);
        } else {
            library.extend(schedule.map(&pending, process)?);
        }
    }
    let mut counts = [0; 3];
    for e in library
        .values()
        .flat_map(|d| &d.events)
        .filter(|e| opts.accepts(e))
    {
        counts[match e.channel.as_str() {
            "visual" => 0,
            "ocr" => 1,
            _ => 2,
        }] += 1;
    }
    let mut hits = Vec::new();
    if let Some(query) = query {
        for list in schedule.map(&selected, |path| {
            let document = &library[path];
            query.search(path, document.duration, &document.events, opts, cancel)
        })? {
            hits.extend(list);
        }
        hits.sort_by(|a, b| {
            match opts.order.as_str() {
                "earliest" => a.start.cmp(&b.start),
                "latest" => b.start.cmp(&a.start),
                "source" => a.path.cmp(&b.path),
                "duration" => (b.end - b.start).cmp(&(a.end - a.start)),
                _ => b.score.total_cmp(&a.score),
            }
            .then_with(|| a.path.cmp(&b.path))
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.end.cmp(&b.end))
        });
    }
    let total = hits.len();
    let hits = hits
        .into_iter()
        .skip(opts.offset)
        .take(if opts.limit == 0 {
            usize::MAX
        } else {
            opts.limit
        })
        .collect();
    check(cancel)?;
    // A search of one file or subfolder must not evict other indexed titles.
    let subset = req.action == "search";
    if !pending.is_empty() || !old.is_empty() && !subset {
        if analysis_key(opts, &example_files(opts, cancel)?)? != analysis {
            return Err("Examples changed during indexing".into());
        }
        for (path, doc) in &library {
            check(cancel)?;
            if input_key(Path::new(path), doc.captions)?.0 != doc.stamp {
                return Err(format!("Source changed while indexing {path}"));
            }
        }
        if subset {
            library.extend(old);
        }
        cache::publish(&index, &library, cancel)?;
    }
    Ok(Report {
        index,
        sources: selected.len(),
        analyzed: pending.len(),
        counts,
        workers: schedule.workers,
        active: schedule.peak.load(Ordering::Relaxed),
        total,
        hits,
    })
}

pub fn field_for_action(action: &str, key: &str) -> bool {
    match action {
        "jump" => matches!(
            key,
            "action"
                | "source"
                | "timestamp_ms"
                | "visual"
                | "ocr"
                | "ocr_confidence"
                | "ocr_language"
        ),
        "index" | "reindex" => !matches!(
            key,
            "query"
                | "timestamp_ms"
                | "order"
                | "limit"
                | "offset"
                | "start_ms"
                | "end_ms"
                | "max_gap_ms"
        ),
        _ => key != "timestamp_ms",
    }
}
