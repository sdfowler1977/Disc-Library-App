// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Application selection and continuous, bounded multichannel PCM input shared
//! by Studio and the audio-only recorder.
use super::{text, R};
use crate::memory_budget;
#[cfg(windows)]
use disc_os_ffi::audio_sessions::{enumerate_sessions, windows, PerAppCapture};
use disc_os_ffi::pipewire_audio::{
    channel_layout_name, channel_layout_positions, parse_channel_position, AudioSession,
    CaptureFormat, MAX_AUDIO_CHANNELS,
};
#[cfg(target_os = "linux")]
use disc_os_ffi::{
    pipewire_audio::{enumerate_sessions, PerAppCapture},
    window_inventory::windows,
};
use serde_json::{json, Value};
#[cfg(target_os = "linux")]
use std::path::Path;
use std::{
    sync::atomic::{AtomicU64, Ordering},
    sync::mpsc,
    time::Duration,
};

type Window = (u32, String, String, String);

fn executable(session: &AudioSession) -> String {
    #[cfg(target_os = "linux")]
    if let Ok(path) = std::fs::read_link(format!("/proc/{}/exe", session.pid)) {
        return path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
    }
    session.name.clone()
}

pub(super) fn list_sessions() -> R<Value> {
    let sessions = enumerate_sessions()?;
    let inventory = windows();
    let entries: Vec<_> = sessions
        .iter()
        .map(|s| {
            let windows: Vec<_> = inventory
                .iter()
                .filter(|w| w.0 == s.pid)
                .map(|w| {
                    json!({
                        "title": w.1,
                        "class": w.2,
                        "executable": w.3,
                        "window": format!("{}:{}:{}", w.1, w.2, w.3)
                    })
                })
                .collect();
            let mut entry = json!({
                "pid": s.pid,
                "node_id": s.node_id,
                "name": s.name,
                "detail": s.detail,
                "windows": windows,
                "executable": executable(s),
            });
            if s.sample_rate > 0 {
                entry["sample_rate"] = json!(s.sample_rate);
            }
            if s.channels > 0 {
                entry["channels"] = json!(s.channels);
                entry["channel_layout"] = json!(channel_layout_name(s.channels, &s.channel_map));
                if !s.channel_map.is_empty() {
                    entry["channel_map"] = json!(s.channel_map);
                }
            }
            entry
        })
        .collect();
    Ok(json!({"status": "ok", "count": entries.len(), "sessions": entries}))
}

pub(super) fn parse_capture_format(input: &Value) -> R<CaptureFormat> {
    let sample_rate = match input.get("sample_rate") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let rate = v
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n >= 1)
                .ok_or("sample_rate must be a whole number of Hz greater than zero.")?;
            Some(rate)
        }
    };
    let explicit_channels = match input.get("channels") {
        None | Some(Value::Null) => None,
        Some(v) => {
            let ch = v
                .as_u64()
                .and_then(|n| u16::try_from(n).ok())
                .filter(|&n| (1..=MAX_AUDIO_CHANNELS).contains(&n))
                .ok_or_else(|| {
                    format!("channels must be a whole number between 1 and {MAX_AUDIO_CHANNELS}.")
                })?;
            Some(ch)
        }
    };
    let layout_positions = match text(input, "channel_layout")? {
        None => None,
        Some(layout) if layout.eq_ignore_ascii_case("source") => None,
        Some(layout) => Some(channel_layout_positions(layout).ok_or(
            "Unsupported channel_layout. Choose source, mono, stereo, surround_2_1, surround_3_0, surround_4_0, surround_5_0, surround_5_1 or surround_7_1.",
        )?),
    };
    let explicit_map = match input.get("channel_map") {
        None | Some(Value::Null) => None,
        Some(Value::Array(items)) => {
            if items.is_empty() || items.len() > usize::from(MAX_AUDIO_CHANNELS) {
                return Err(format!(
                    "channel_map must list between 1 and {MAX_AUDIO_CHANNELS} channel names."
                ));
            }
            let mut names = Vec::with_capacity(items.len());
            for item in items {
                let raw = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty() && !s.contains('\0'))
                    .ok_or("Each entry in channel_map must be a non-empty channel name.")?;
                if parse_channel_position(raw).is_none() {
                    return Err(format!("Unsupported channel_map entry {raw:?}."));
                }
                names.push(raw.to_ascii_uppercase());
            }
            Some(names)
        }
        Some(_) => return Err("channel_map must be an array of channel names.".into()),
    };

    if let (Some(ch), Some(layout)) = (explicit_channels, &layout_positions) {
        if usize::from(ch) != layout.len() {
            return Err(format!(
                "channels ({ch}) conflicts with channel_layout ({} channels).",
                layout.len()
            ));
        }
    }
    if let (Some(ch), Some(map)) = (explicit_channels, &explicit_map) {
        if usize::from(ch) != map.len() {
            return Err(format!(
                "channels ({ch}) conflicts with channel_map ({} entries).",
                map.len()
            ));
        }
    }
    if let (Some(layout), Some(map)) = (&layout_positions, &explicit_map) {
        if layout.len() != map.len() {
            return Err(format!(
                "channel_layout ({} channels) conflicts with channel_map ({} entries).",
                layout.len(),
                map.len()
            ));
        }
    }

    let channel_map = explicit_map.or(layout_positions).unwrap_or_default();
    let channels = explicit_channels.or_else(|| {
        if channel_map.is_empty() {
            None
        } else {
            Some(channel_map.len() as u16)
        }
    });
    Ok(CaptureFormat {
        sample_rate,
        channels,
        channel_map,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Single,
    Include,
    Exclude,
}
impl Mode {
    fn parse(input: &Value) -> R<Self> {
        let default = if cfg!(windows) {
            "include_tree"
        } else {
            "single_pid"
        };
        match text(input, "mode")?.unwrap_or(default).to_ascii_lowercase().as_str() {
            "single_pid" => Ok(Self::Single),
            "include_tree" => Ok(Self::Include),
            "exclude_from_system_mix" | "exclude_tree" => Ok(Self::Exclude),
            _ => Err("Unsupported per-app audio mode. Use single_pid, include_tree or exclude_from_system_mix.".into()),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Single => "single_pid",
            Self::Include => "include_tree",
            Self::Exclude => "exclude_from_system_mix",
        }
    }
}

enum Selector {
    Pid(u32),
    Executable(String),
    Window {
        title: String,
        class: String,
        exe: String,
        priority: String,
    },
}

fn same_name(a: &str, b: &str) -> bool {
    !a.is_empty()
        && if cfg!(windows) {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
}
impl Selector {
    fn parse(input: &Value) -> R<Self> {
        let window = text(input, "window")?;
        let executable = text(input, "executable")?;
        let priority = text(input, "match_priority")?.unwrap_or("executable");
        if !matches!(priority, "class" | "title" | "executable") {
            return Err("match_priority must be class, executable or title.".into());
        }
        match (input.get("pid"), window, executable) {
            (None | Some(Value::Null), None, None) => {
                Err("The per-app audio start action needs a pid, window or executable.".into())
            }
            (Some(v), None, None) if v.is_number() => v
                .as_u64()
                .and_then(|p| u32::try_from(p).ok())
                .filter(|p| *p != 0)
                .map(Self::Pid)
                .ok_or_else(|| "The pid must be a whole number between 1 and 4294967295.".into()),
            (Some(_), None, None) => Err("The pid must be a whole number.".into()),
            (None, None, Some(exe)) => Ok(Self::Executable(exe.into())),
            (None, Some(key), None) => {
                // Split from the right so titles containing ':' round trip.
                let mut parts = key.rsplitn(3, ':');
                let exe = parts.next().unwrap_or_default().trim();
                let class = parts.next().unwrap_or_default().trim();
                let title = parts
                    .next()
                    .ok_or("window must use title:class:executable")?
                    .trim();
                if title.is_empty()
                    && !match priority {
                        "class" => !class.is_empty(),
                        "executable" => !exe.is_empty(),
                        _ => false,
                    }
                {
                    return Err("The window selector contains no usable match field.".into());
                }
                Ok(Self::Window {
                    title: title.into(),
                    class: class.into(),
                    exe: exe.into(),
                    priority: priority.into(),
                })
            }
            _ => Err("Choose exactly one pid, window or executable.".into()),
        }
    }
    fn rank(&self, w: &Window) -> Option<u8> {
        let Self::Window {
            title,
            class,
            exe,
            priority,
        } = self
        else {
            return None;
        };
        let exact = !title.is_empty() && *title == w.1;
        let same_class = same_name(class, &w.2);
        let same_exe = same_name(exe, &w.3);
        if exact {
            Some(2 - u8::from(same_class) - u8::from(same_exe))
        } else if (priority == "class" && same_class) || (priority == "executable" && same_exe) {
            Some(3)
        } else {
            None
        }
    }
    fn resolve(&self, sessions: &[AudioSession], previous: Option<u32>) -> Option<u32> {
        match self {
            Self::Pid(pid) => Some(*pid),
            Self::Executable(exe) => sessions
                .iter()
                .filter(|s| {
                    #[cfg(target_os = "linux")]
                    if Path::new(exe).is_absolute() {
                        return std::fs::read_link(format!("/proc/{}/exe", s.pid))
                            .is_ok_and(|p| p == Path::new(exe));
                    }
                    same_name(exe, &executable(s))
                })
                .map(|s| s.pid)
                .min_by_key(|&p| (Some(p) != previous, p)),
            Self::Window { .. } => windows()
                .iter()
                .filter_map(|w| self.rank(w).map(|rank| (rank, Some(w.0) != previous, w.0)))
                .min()
                .map(|(_, _, p)| p),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Selection {
    pid: u32,
    #[cfg(target_os = "linux")]
    nodes: Vec<u32>,
    #[cfg(target_os = "linux")]
    hint_rate: u32,
    #[cfg(target_os = "linux")]
    hint_channels: u16,
}

#[cfg(target_os = "linux")]
fn select_nodes(mode: Mode, tree: &[u32], sessions: &[AudioSession]) -> Vec<u32> {
    let mut nodes: Vec<_> = sessions
        .iter()
        .filter(|s| match mode {
            Mode::Single => s.pid == tree[0],
            Mode::Include => tree.contains(&s.pid),
            Mode::Exclude => !tree.contains(&s.pid),
        })
        .map(|s| s.node_id)
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    nodes
}

impl Selection {
    fn current(target: &Selector, mode: Mode, previous: Option<u32>) -> R<Option<Self>> {
        #[cfg(windows)]
        {
            let _ = mode;
            if let Selector::Pid(pid) = target {
                return Ok(Some(Self { pid: *pid }));
            }
        }
        let sessions = enumerate_sessions()?;
        let Some(pid) = target.resolve(&sessions, previous) else {
            return Ok(None);
        };
        #[cfg(target_os = "linux")]
        {
            // A stale exclusion must not silently turn into a full mix.
            if mode == Mode::Exclude && !Path::new(&format!("/proc/{pid}")).is_dir() {
                return Ok(None);
            }
            let tree = if mode == Mode::Single {
                vec![pid]
            } else {
                process_tree(pid)?
            };
            let nodes = select_nodes(mode, &tree, &sessions);
            if nodes.is_empty() {
                return Ok(None);
            }
            let hint_rate = sessions
                .iter()
                .filter(|s| nodes.contains(&s.node_id))
                .map(|s| s.sample_rate)
                .max()
                .filter(|&r| r > 0)
                .unwrap_or(48_000);
            let hint_channels = sessions
                .iter()
                .filter(|s| nodes.contains(&s.node_id))
                .map(|s| s.channels)
                .max()
                .filter(|&c| c > 0)
                .unwrap_or(2);
            Ok(Some(Self {
                pid,
                nodes,
                hint_rate,
                hint_channels,
            }))
        }
        #[cfg(windows)]
        Ok(Some(Self { pid }))
    }
    fn open(&self, mode: Mode, limit: Option<usize>, format: &CaptureFormat) -> R<PerAppCapture> {
        #[cfg(target_os = "linux")]
        {
            let _ = mode;
            PerAppCapture::open_nodes_with_format(&self.nodes, limit, format)
        }
        #[cfg(windows)]
        PerAppCapture::open_with_format(self.pid, mode.name(), limit, format)
    }
}

// Account for the callback queue, the drained block, the mixer and a
// replacement stream during a graph change. A live input is never admitted
// by evicting another live input to make room.
struct Reservation {
    key: String,
    samples: Option<usize>,
}
impl Reservation {
    fn acquire(sample_rate: u32, channels: u16) -> R<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let policy = memory_budget::shared_policy();
        let key = format!("audio input {}", NEXT.fetch_add(1, Ordering::Relaxed));
        let mut ledger = memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        ledger.refresh_host_capacity(policy.capacity);
        let available = ledger.status().headroom_system;
        let samples = queue_limit(&policy, available, sample_rate, channels)?;
        let bytes = samples.map_or(0, |s| s as u64 * 16);
        ledger
            .load(&key, bytes, 0)
            .map_err(|_| "Insufficient audio input memory budget")?;
        Ok(Self { key, samples })
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        memory_budget::unload_shared(&self.key);
    }
}

fn queue_limit(
    policy: &memory_budget::BudgetPolicy,
    available: u64,
    sample_rate: u32,
    channels: u16,
) -> R<Option<usize>> {
    if policy.mode.is_yolo() {
        return Ok(None);
    }
    let ch = u64::from(channels.max(1));
    let rate = u64::from(sample_rate.max(1));
    let second = rate.saturating_mul(ch).saturating_mul(4);
    let working = if policy.mode == memory_budget::ResourceMode::Performance {
        second.saturating_mul(8)
    } else {
        second.saturating_mul(2)
    };
    let min_bytes = 1024u64.saturating_mul(ch).saturating_mul(4);
    let bytes = memory_budget::capture_ring_budget(policy, working)
        .min(working)
        .min(available / 4);
    if bytes < min_bytes {
        return Err("Insufficient memory budget for an audio block.".into());
    }
    let frames = bytes / (4 * ch);
    Ok(Some((frames * ch) as usize))
}

#[cfg(target_os = "linux")]
fn transient_graph_error(error: &str) -> bool {
    error.contains("is unavailable") || error.contains("disconnected during setup")
}

// Discovery runs outside the real-time Studio tick. Only a graph change
// transfers a new capture handle. A vanished app remains subscribed.
type Update = R<Option<(u32, PerAppCapture)>>;
enum Command {
    Refresh,
    Stop,
}
pub(crate) struct AppStream {
    capture: Option<PerAppCapture>,
    pid: u32,
    mode: Mode,
    sample_rate: u32,
    channels: u16,
    channel_map: Vec<String>,
    updates: mpsc::Receiver<Update>,
    cancel: mpsc::Sender<Command>,
    restartable: bool,
    _budget: Reservation,
}

impl AppStream {
    pub(crate) fn open(input: &Value) -> R<Self> {
        let selector = Selector::parse(input)?;
        let restartable = !matches!(selector, Selector::Pid(_));
        let mode = Mode::parse(input)?;
        let requested_format = parse_capture_format(input)?;

        #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
        let mut last_error: Option<String> = None;
        let mut opened = None;
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
        for attempt in 0..3 {
            let active = Selection::current(&selector, mode, None)?;
            let selected = active.ok_or(
                "The selected application has no audio output stream matching this target.",
            )?;
            #[cfg(target_os = "linux")]
            let (est_rate, est_channels) = (
                requested_format.sample_rate.unwrap_or(selected.hint_rate),
                requested_format.channels.unwrap_or(selected.hint_channels),
            );
            #[cfg(windows)]
            let (est_rate, est_channels) = (
                requested_format.sample_rate.unwrap_or(48_000),
                requested_format.channels.unwrap_or(2),
            );
            let budget = Reservation::acquire(est_rate, est_channels)?;
            let limit = budget.samples;
            match selected.open(mode, limit, &requested_format) {
                Ok(capture) => {
                    opened = Some((selected, budget, capture));
                    break;
                }
                #[cfg(target_os = "linux")]
                Err(err) if attempt < 2 && transient_graph_error(&err) => {
                    last_error = Some(err);
                    std::thread::sleep(Duration::from_millis(40));
                }
                Err(err) => return Err(err),
            }
        }
        let (selected, budget, capture) = opened.ok_or_else(|| {
            last_error.unwrap_or_else(|| {
                "The selected application has no audio output stream matching this target.".into()
            })
        })?;

        let pid = selected.pid;
        let sample_rate = capture.sample_rate();
        let channels = capture.channels();
        let channel_map = capture.channel_map().to_vec();
        // Lock reconnects to the negotiated stream format so the active
        // encoder never receives a mismatched sample rate or channel count.
        let locked_format = CaptureFormat {
            sample_rate: Some(sample_rate),
            channels: Some(channels),
            channel_map: channel_map.clone(),
        };
        let limit = budget.samples;
        let mut active = Some(selected);
        let capture = Some(capture);
        let (tx, updates) = mpsc::sync_channel(1);
        let (cancel, stop) = mpsc::channel();
        std::thread::Builder::new()
            .name("audio sessions".into())
            .spawn(move || loop {
                match stop.recv_timeout(Duration::from_millis(250)) {
                    Ok(Command::Stop) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    Ok(Command::Refresh) => active = None,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                }
                let next = match Selection::current(&selector, mode, active.as_ref().map(|s| s.pid))
                {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        break;
                    }
                };
                if next == active {
                    continue;
                }
                let update = next
                    .as_ref()
                    .map(|selection| {
                        selection
                            .open(mode, limit, &locked_format)
                            .map(|c| (selection.pid, c))
                    })
                    .transpose();
                if let Err(error) = update {
                    // The session graph can change between discovery and bind.
                    // Discard the old selection and retry with a fresh snapshot.
                    if active.is_none() {
                        let _ = tx.send(Err(error));
                        break;
                    }
                    active = None;
                    if tx.send(Ok(None)).is_err() {
                        break;
                    }
                } else {
                    active = next;
                    if tx.send(update).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            capture,
            pid,
            mode,
            sample_rate,
            channels,
            channel_map,
            updates,
            cancel,
            restartable,
            _budget: budget,
        })
    }
    pub(crate) fn read(&mut self) -> R<Vec<f32>> {
        let mut samples = Vec::new();
        if let Some(capture) = &self.capture {
            #[cfg(windows)]
            let disconnected = match capture.read() {
                Ok(block) => {
                    samples = block;
                    false
                }
                Err(_) if capture.target_exited() => true,
                Err(e) => return Err(e),
            };
            #[cfg(target_os = "linux")]
            let disconnected = {
                samples = capture.read()?;
                !capture.is_running()
            };
            if disconnected {
                self.capture = None;
                if self.restartable || cfg!(target_os = "linux") {
                    let _ = self.cancel.send(Command::Refresh);
                }
            }
        }
        match self.updates.try_recv() {
            Ok(update) => {
                self.capture = update?.map(|(pid, capture)| {
                    self.pid = pid;
                    capture
                });
            }
            Err(mpsc::TryRecvError::Disconnected) => {
                return Err("Audio session subscription stopped.".into())
            }
            Err(mpsc::TryRecvError::Empty) => {}
        }
        Ok(samples)
    }
}
impl Drop for AppStream {
    fn drop(&mut self) {
        let _ = self.cancel.send(Command::Stop);
    }
}

/// Every process id in the target's process tree, the target first.
///
/// The tree is read straight from the kernel's process table - each entry's
/// parent id lives in `/proc/<pid>/stat` - and no external program runs. A
/// target with no children is its own tree.
#[cfg(target_os = "linux")]
fn process_tree(root: u32) -> R<Vec<u32>> {
    let mut children: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
    let Ok(entries) = std::fs::read_dir("/proc") else {
        return Err("Cannot enumerate the process tree.".into());
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        let stat_path = std::path::Path::new("/proc").join(&name).join("stat");
        let Ok(stat) = std::fs::read_to_string(stat_path) else {
            continue;
        };
        // The stat line is `pid (comm) state ppid ...`; the command name may
        // itself contain spaces and parentheses, so the last ')' anchors the
        // fields that follow it.
        let Some((_, fields)) = stat.rsplit_once(')') else {
            continue;
        };
        let mut words = fields.split_whitespace();
        let _state = words.next();
        let Some(ppid) = words.next().and_then(|word| word.parse::<u32>().ok()) else {
            continue;
        };
        children.entry(ppid).or_default().push(pid);
    }
    let mut tree = vec![root];
    let mut frontier = vec![root];
    let mut seen = std::collections::BTreeSet::from([root]);
    while let Some(parent) = frontier.pop() {
        if let Some(kids) = children.get(&parent) {
            for &kid in kids {
                if seen.insert(kid) {
                    tree.push(kid);
                    frontier.push(kid);
                }
            }
        }
    }
    Ok(tree)
}

pub(super) fn validate(input: &Value) -> R<CaptureFormat> {
    Mode::parse(input)?;
    Selector::parse(input)?;
    parse_capture_format(input)
}
impl AppStream {
    pub(super) fn pid(&self) -> u32 {
        self.pid
    }
    pub(super) fn mode(&self) -> &'static str {
        self.mode.name()
    }
    pub(super) fn attached(&self) -> bool {
        self.capture.is_some()
    }
    pub(super) fn sample_limit(&self) -> Option<usize> {
        self._budget.samples
    }
    pub(super) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
    pub(super) fn channels(&self) -> u16 {
        self.channels
    }
    pub(super) fn channel_map(&self) -> &[String] {
        &self.channel_map
    }
    pub(super) fn channel_layout(&self) -> String {
        channel_layout_name(self.channels, &self.channel_map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};

    #[test]
    fn window_priority_prefers_exact_title_and_limits_fallback() {
        let exact = (1, "Project: Live".into(), "Other".into(), "other".into());
        let class = (2, "New title".into(), "Desk".into(), "other".into());
        let exe = (3, "New title".into(), "Other".into(), "player".into());
        for (priority, allow_class, allow_exe) in [
            ("class", true, false),
            ("executable", false, true),
            ("title", false, false),
        ] {
            let selector = Selector::parse(
                &json!({"window":"Project: Live:Desk:player","match_priority":priority}),
            )
            .unwrap();
            assert!(selector.rank(&exact).unwrap() < 3);
            assert_eq!(selector.rank(&class).is_some(), allow_class);
            assert_eq!(selector.rank(&exe).is_some(), allow_exe);
        }
        assert!(Selector::parse(&json!({"window":"bad"})).is_err());
        assert!(Selector::parse(&json!({"window":"::","match_priority":"class"})).is_err());
        assert!(Selector::parse(&json!({"pid":1,"executable":"player"})).is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn one_pid_a_tree_and_its_complement_are_different_sets() {
        let sessions =
            [(1, 100), (1, 101), (2, 102), (3, 103)].map(|(pid, node_id)| AudioSession {
                pid,
                node_id,
                name: "player".into(),
                detail: String::new(),
                sample_rate: 48_000,
                channels: 2,
                channel_map: vec!["FL".into(), "FR".into()],
            });
        assert_eq!(select_nodes(Mode::Single, &[1, 2], &sessions), [100, 101]);
        assert_eq!(
            select_nodes(Mode::Include, &[1, 2], &sessions),
            [100, 101, 102]
        );
        for name in ["exclude_tree", "exclude_from_system_mix"] {
            let mode = Mode::parse(&json!({"mode":name})).unwrap();
            assert_eq!(select_nodes(mode, &[1, 2], &sessions), [103]);
        }
    }

    #[test]
    fn queue_respects_shared_headroom_and_yolo_lifts_the_software_limit() {
        for mode in [
            ResourceMode::Standard,
            ResourceMode::Performance,
            ResourceMode::Yolo,
        ] {
            let policy = BudgetPolicy::with_ceiling(
                mode,
                MemoryCapacity::default(),
                0,
                Ceiling::Bytes(65536),
            );
            if mode.is_yolo() {
                assert_eq!(queue_limit(&policy, 0, 96_000, 6).unwrap(), None);
            } else {
                assert!(queue_limit(&policy, 1024, 48_000, 2).is_err());
                assert_eq!(queue_limit(&policy, 65536, 48_000, 2).unwrap(), Some(4096));
                assert_eq!(
                    queue_limit(&policy, 131_072, 96_000, 6).unwrap(),
                    Some(8190)
                );
            }
        }
    }

    #[test]
    fn capture_format_parses_multichannel_and_rejects_conflicts() {
        let fmt = parse_capture_format(&json!({
            "sample_rate": 96_000,
            "channel_layout": "surround_5_1"
        }))
        .unwrap();
        assert_eq!(fmt.sample_rate, Some(96_000));
        assert_eq!(fmt.channels, Some(6));
        assert_eq!(fmt.channel_map, ["FL", "FR", "FC", "LFE", "SL", "SR"]);

        let custom = parse_capture_format(&json!({
            "sample_rate": 44_100,
            "channels": 4,
            "channel_map": ["fl", "fr", "rl", "rr"]
        }))
        .unwrap();
        assert_eq!(custom.sample_rate, Some(44_100));
        assert_eq!(custom.channels, Some(4));
        assert_eq!(custom.channel_map, ["FL", "FR", "RL", "RR"]);

        assert!(parse_capture_format(&json!({"sample_rate": 0})).is_err());
        assert!(parse_capture_format(&json!({"channels": 0})).is_err());
        assert!(parse_capture_format(&json!({"channels": 65})).is_err());
        assert!(parse_capture_format(&json!({"channel_layout": "surround_9_9"})).is_err());
        assert!(
            parse_capture_format(&json!({"channels": 2, "channel_layout": "surround_5_1"}))
                .is_err()
        );
        assert!(parse_capture_format(&json!({"channel_map": ["INVALID"]})).is_err());
    }
}
