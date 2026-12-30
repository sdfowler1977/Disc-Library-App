//! System B subtitle extraction and DVB timed-text carriage.
mod charset;
mod decoder;
mod output;
mod transport;

use crate::memory_budget::{self, ResourceMode};
use std::{
    fs::File,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Inspect,
    Extract,
    Embed,
}

#[derive(Clone, Debug)]
pub struct Config {
    pub page: u16,
    pub pid: u16,
    pub language: String,
    pub charset: String,
    pub boxes: String,
    pub format: String,
    pub timeline: String,
    pub final_hold_ms: u64,
    pub output_pid: u16,
    pub workers: usize,
    pub resource_mode: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            page: 0,
            pid: 0,
            language: "auto".into(),
            charset: "auto".into(),
            boxes: "auto".into(),
            format: "srt".into(),
            timeline: "media".into(),
            final_hold_ms: 3000,
            output_pid: 0,
            workers: 0,
            resource_mode: "auto".into(),
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if self.page != 0 && !(100..=899).contains(&self.page) {
            return Err("Use page 100–899 or 0 for automatic selection".into());
        }
        for pid in [self.pid, self.output_pid] {
            if pid != 0 && !(0x20..=0x1ffe).contains(&pid) {
                return Err("Use PID 32–8190 or 0 for automatic selection".into());
            }
        }
        if self.language != "auto"
            && (self.language.len() != 3 || !self.language.bytes().all(|b| b.is_ascii_alphabetic()))
        {
            return Err("Language must be auto or a three-letter ISO 639-2 code".into());
        }
        if self.charset != "auto" && charset::designation(&self.charset).is_none() {
            return Err("Unknown teletext character set. Use auto or the ISO 639-2 code of a teletext alphabet".into());
        }
        if !matches!(self.boxes.as_str(), "auto" | "boxed" | "all") {
            return Err("Invalid teletext box selection".into());
        }
        if !matches!(self.format.as_str(), "srt" | "vtt" | "ttml") {
            return Err("Invalid subtitle format".into());
        }
        if !matches!(self.timeline.as_str(), "media" | "pts") {
            return Err("Invalid subtitle timeline".into());
        }
        if self.final_hold_ms == 0 || self.final_hold_ms > i64::MAX as u64 / 90 {
            return Err("Invalid final subtitle duration".into());
        }
        if self.resource_mode != "auto" && ResourceMode::parse_strict(&self.resource_mode).is_none()
        {
            return Err("Invalid resource mode".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Service {
    pub pid: u16,
    pub page: u16,
    pub language: String,
    pub hearing_impaired: bool,
    pub headers: u64,
    pub untimed: u64,
    pub clock_error: bool,
    pub cues: usize,
    pub designation: u8,
}

#[derive(Debug)]
pub struct Cue {
    /// Unwrapped presentation times in 90 kHz ticks on the chosen timeline.
    pub start: i64,
    pub end: i64,
    pub text: String,
}

#[derive(Debug)]
pub struct Report {
    pub services: Vec<Service>,
    pub selected: Option<usize>,
    pub cues: Vec<Cue>,
    pub origin_pts: i64,
    pub output_pid: Option<u16>,
    pub packets: u64,
    pub packet_bytes: usize,
    pub damaged: usize,
    pub losses: u64,
    pub pcr_fallbacks: u64,
    pub workers: usize,
    pub active_workers: usize,
    pub resource_mode: &'static str,
    pub bytes: u64,
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Acquire) {
        Err("Teletext operation cancelled".into())
    } else {
        Ok(())
    }
}

fn canonical(lang: &str) -> &str {
    match lang {
        "ger" => "deu",
        "fre" => "fra",
        "gre" => "ell",
        "slo" => "slk",
        "cze" => "ces",
        "rum" => "ron",
        "dut" => "nld",
        "wel" => "cym",
        "alb" => "sqi",
        "baq" => "eus",
        "ice" => "isl",
        "mac" => "mkd",
        _ => lang,
    }
}

pub fn process(
    source: &Path,
    destination: Option<&Path>,
    action: Action,
    cfg: &Config,
    cancel: &AtomicBool,
) -> Result<Report> {
    cfg.validate()?;
    check_cancel(cancel)?;
    match (action, destination) {
        (Action::Inspect, Some(_)) => return Err("Inspection does not write an output".into()),
        (Action::Inspect, None) => (),
        (_, None) => return Err("A subtitle output path is required".into()),
        (_, Some(path)) => {
            if source == path || disc_os_ffi::fs::same_file_identity(source, path) {
                return Err("Subtitle output must differ from the source recording".into());
            }
            if path.symlink_metadata().is_ok_and(|m| !m.is_file()) {
                return Err("Subtitle output must be a regular file".into());
            }
        }
    }
    let mut budget = memory_budget::effective_config();
    if let Some(mode) = ResourceMode::parse_strict(&cfg.resource_mode) {
        budget.mode = mode;
    }
    let _budget_guard = memory_budget::enter_local_config(budget);
    let policy = memory_budget::shared_system_policy();
    let limits = policy.runtime_limits();
    let workers = if cfg.workers == 0 {
        limits.cpu_cores
    } else {
        cfg.workers
    };
    let mut input = File::open(source)
        .map_err(|e| format!("Cannot open recording {}: {e}", source.display()))?;
    let metadata = input.metadata().map_err(|e| e.to_string())?;
    if !metadata.is_file() {
        return Err("Expected a transport recording file".into());
    }
    let layout = transport::Layout::probe(&mut input)?;
    let io = limits
        .io_chunk_bytes
        .min(usize::try_from(metadata.len()).unwrap_or(usize::MAX));
    let mut scan = transport::scan(&mut input, layout, cfg, workers, io, cancel)?;
    let language = cfg.language.to_ascii_lowercase();
    let mut services = vec![];
    let mut candidates = vec![];
    for (&(pid, page), state) in &scan.decoder.pages {
        let unknown = matches!(state.language.as_str(), "" | "und");
        let lang = if unknown { "und" } else { &state.language };
        if (cfg.page == 0 || cfg.page == page)
            && (cfg.pid == 0 || cfg.pid == pid)
            && (language == "auto" || unknown || canonical(&language) == canonical(lang))
            && !state.clock_error
            && !state.displays.is_empty()
        {
            candidates.push((unknown, state.kind == 0, state.kind == 5, services.len()));
        }
        services.push(Service {
            pid,
            page,
            language: lang.into(),
            hearing_impaired: state.kind == 5,
            headers: state.headers,
            untimed: state.untimed,
            clock_error: state.clock_error,
            cues: state.displays.len(),
            designation: state.set,
        });
    }
    let selected = candidates.into_iter().min().map(|(_, _, _, i)| i);
    let mut report = Report {
        services,
        selected,
        cues: vec![],
        origin_pts: 0,
        output_pid: None,
        packets: scan.packets,
        packet_bytes: layout.stride,
        damaged: scan.decoder.damaged,
        losses: scan.losses,
        pcr_fallbacks: scan.pcr_fallbacks,
        workers,
        active_workers: scan.decoder.parallelism,
        resource_mode: policy.mode.key(),
        bytes: 0,
    };
    let Some(index) = selected else {
        if action == Action::Inspect
            && cfg.page == 0
            && cfg.pid == 0
            && language == "auto"
            && !report.services.is_empty()
        {
            return Ok(report);
        }
        return Err(format!(
            "No timed teletext subtitles for page {}, PID {}, language {} ({} services found)",
            cfg.page,
            cfg.pid,
            language,
            report.services.len()
        ));
    };
    let service = &mut report.services[index];
    if service.language == "und" && language != "auto" {
        service.language = language;
    }
    let (origin, end) = scan.bounds(service.pid);
    let state = scan
        .decoder
        .pages
        .get_mut(&(service.pid, service.page))
        .unwrap();
    let first = state.displays[0].start;
    let last_header = state.last_time.unwrap_or(first);
    let media_start = origin.map_or(first, |t| transport::nearest(t, first));
    report.origin_pts = if action == Action::Embed || (cfg.timeline == "media" && origin.is_some())
    {
        media_start
    } else {
        0
    };
    for display in std::mem::take(&mut state.displays) {
        check_cancel(cancel)?;
        let stop = match display.end {
            Some(t) => t,
            None => state
                .last_time
                .unwrap_or(display.start)
                .checked_add((cfg.final_hold_ms * 90) as i64)
                .ok_or("Final subtitle timestamp overflow")?,
        };
        if stop <= report.origin_pts {
            continue;
        }
        report.cues.push(Cue {
            start: (display.start - report.origin_pts).max(0),
            end: stop
                .checked_sub(report.origin_pts)
                .ok_or("Subtitle timestamp overflow")?,
            text: display.text,
        });
    }
    if report.cues.is_empty() {
        return Err("No teletext cues on the selected timeline".into());
    }
    if let Some(path) = destination {
        let mut staged = output::Staged::new(path)?;
        if action == Action::Embed {
            let program = scan
                .program(service.pid)
                .ok_or("Embedding requires a program map for the teletext PID")?;
            let target = if cfg.output_pid != 0 {
                if scan.taken.contains(&cfg.output_pid) {
                    return Err("Subtitle output PID is already in use".into());
                }
                cfg.output_pid
            } else {
                (0x20..=0x1ffe)
                    .find(|pid| !scan.taken.contains(pid))
                    .ok_or("No available subtitle PID")?
            };
            // An explicit clear or refresh can be the last clock sample in a
            // recording, even when the audio/video ended earlier.
            let duration = end
                .zip(origin)
                .map_or(0, |(end, start)| end - start)
                .max(last_header - media_start);
            let track = output::Track {
                service,
                program,
                target,
                origin: media_start,
                duration,
                cues: &report.cues,
            };
            track.embed(&mut input, layout, io, staged.writer(), cancel)?;
            report.output_pid = Some(target);
        } else {
            output::sidecar(
                staged.writer(),
                &report.cues,
                &service.language,
                &cfg.format,
                cancel,
            )?;
        }
        let after = input.metadata().map_err(|e| e.to_string())?;
        if after.len() != metadata.len() || after.modified().ok() != metadata.modified().ok() {
            return Err("The source recording changed while reading subtitles".into());
        }
        report.bytes = staged.publish(path, cancel)?;
    }
    Ok(report)
}
