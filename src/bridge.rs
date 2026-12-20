use crate::queue::{home, Job};
use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver},
        Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};
pub fn watch(root: String, live: Arc<AtomicBool>) -> Receiver<PathBuf> {

    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut seen = HashMap::new();
        let mut first = true;
        loop {
            if !live.load(Ordering::Relaxed) {
                break;
            }
            if let Ok(dir) = fs::read_dir(&root) {
                for e in dir.flatten() {
                    let p = e.path();
                    if !matches!(
                        p.extension()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_lowercase()
                            .as_str(),
                        "mp4" | "m4v" | "mkv" | "mov" | "vob" | "m2ts" | "ts" | "avi" | "wmv"
                    ) {
                        continue;
                    }
                    let Ok(m) = p.symlink_metadata() else {
                        continue;
                    };
                    if !m.file_type().is_file() {
                        continue;
                    }
                    let stamp = (m.len(), m.modified().ok());
                    let entry = seen
                        .entry(p.clone())
                        .or_insert((stamp, Instant::now(), first));
                    if entry.0 != stamp {
                        *entry = (stamp, Instant::now(), false)
                    }
                    if !entry.2
                        && m.len() > 1024
                        && entry.1.elapsed().as_secs() >= 15
                        && {
                            let mut o=fs::File::options();o.read(true);
                            #[cfg(windows)] std::os::windows::fs::OpenOptionsExt::share_mode(&mut o,0);
                            o.open(&p).is_ok_and(|f|{
                                #[cfg(unix)] {f.try_lock().is_ok()}
                                #[cfg(windows)] {let _=f;true}
                            })
                        }
                    {
                        if tx.send(p).is_err() {
                            return;
                        }
                        entry.2 = true;
                    }
                }
                first = false;
            }
            thread::sleep(Duration::from_secs(3))
        }
    });
    rx
}

use crate::{
    disc::{self, R},
    media,
    net::{self, field, number, tool, App, Io},
    queue::Config,
};
use serde_json::{json, Value as V};
use std::path::Path;

// ---------------------------------------------------------------------------
// The capture studio RPC surface. The playbooks module and the replay ring
// live beside this file and are declared here because the entry point
// belongs to another lane; both are std-only and start no external program.
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[path = "capture_playbooks.rs"]
mod capture_playbooks;

#[allow(dead_code)]
#[path = "replay_buffer.rs"]
mod replay_buffer;

use crate::screen_capture::{
    config::{EngineSettings, EncoderPreference},
    engine::{self as capture_engine, EngineMode},
    studio::{
        scene::{Layer, Scene, SceneSet, SourceSpec},
        sources::SourceKind,
    },
};
use capture_playbooks::{
    Action, ActionExecutor, Playbook, VariableTable, Value as PlaybookValue, MAX_PLAYBOOK_BYTES,
};
use replay_buffer::{CaptureMode, FlushedClip, ReplayBuffer, ReplayConfig, DEFAULT_BUDGET_BYTES};
use sha2::{Digest, Sha256};

/// The number of audio tracks the studio mixer carries.
const AUDIO_TRACKS: usize = 8;

/// The number of structured studio events kept resident.
const EVENT_HISTORY: usize = 256;

/// The number of playbooks one listing reports at most.
const PLAYBOOK_LISTING: usize = 64;

/// The shortest replay clip, in seconds.
const REPLAY_MIN_SECONDS: u64 = 30;

/// The longest replay clip, in seconds.
const REPLAY_MAX_SECONDS: u64 = 86_400;

/// The gain bounds of one audio track, in decibels.
const GAIN_MIN_DB: f64 = -60.0;
const GAIN_MAX_DB: f64 = 24.0;

/// The codec names the encode profile accepts.
const CODECS: [&str; 3] = ["h264", "hevc", "av1"];

/// One structured studio event: what happened, when, and the bounded detail.
#[derive(Clone, Debug)]
struct StudioEvent {
    seq: u64,
    at_ms: u64,
    kind: String,
    detail: String,
}

impl StudioEvent {
    fn to_json(&self) -> V {
        json!({"seq":self.seq,"at_ms":self.at_ms,"kind":self.kind,"detail":self.detail})
    }
}

/// The mixer state of one audio track.
#[derive(Clone, Debug)]
struct AudioTrackState {
    muted: bool,
    gain_db: f64,
}

/// The encode profile the studio records with.
#[derive(Clone, Debug)]
struct EncodeProfile {
    codec: String,
    preference: String,
}

/// A capture the studio is running.
struct RunningCapture {
    handle: capture_engine::CaptureHandle,
    name: String,
}

/// The live state of the capture studio: scenes, the running capture, the
/// audio mixer, the encode profile, the replay ring and the event log.
struct StudioState {
    scenes: SceneSet,
    settings: EngineSettings,
    capture: Option<RunningCapture>,
    audio: Vec<AudioTrackState>,
    profile: EncodeProfile,
    replay_config: ReplayConfig,
    replay: ReplayBuffer,
    events: std::collections::VecDeque<StudioEvent>,
    next_seq: u64,
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn profile_path() -> PathBuf {
    home().join("capture-profile")
}

fn playbook_dir() -> PathBuf {
    home().join("capture-playbooks")
}

/// The encode profile selection on disk: one line, codec then preference.
fn load_profile() -> EncodeProfile {
    let Ok(text) = fs::read_to_string(profile_path()) else {
        return EncodeProfile {
            codec: "h264".into(),
            preference: "auto".into(),
        };
    };
    let mut words = text.split_whitespace();
    let codec = words.next().unwrap_or("h264");
    let preference = words.next().unwrap_or("auto");
    let codec = if CODECS.contains(&codec) { codec } else { "h264" };
    let preference =
        if matches!(preference, "auto" | "software" | "hardware") { preference } else { "auto" };
    EncodeProfile {
        codec: codec.to_string(),
        preference: preference.to_string(),
    }
}

fn save_profile(profile: &EncodeProfile) -> R<()> {
    fs::write(profile_path(), format!("{} {}\n", profile.codec, profile.preference)).s()?;
    Ok(())
}

impl StudioState {
    fn load() -> Self {
        let config = ReplayConfig::default_for(CaptureMode::Professional);
        Self {
            scenes: SceneSet::load().unwrap_or_else(|_| SceneSet::default_set()),
            settings: EngineSettings::load(),
            capture: None,
            audio: vec![AudioTrackState { muted: false, gain_db: 0.0 }; AUDIO_TRACKS],
            profile: load_profile(),
            replay_config: config,
            replay: ReplayBuffer::new(config),
            events: std::collections::VecDeque::new(),
            next_seq: 1,
        }
    }
}

/// The capture studio behind the RPC surface: one bounded state, every
/// command logged, no command starting an external program.
struct Studio {
    state: Mutex<StudioState>,
}

impl Default for Studio {
    fn default() -> Self {
        Self {
            state: Mutex::new(StudioState::load()),
        }
    }
}

/// A name safe to use as a file name: letters, digits, dashes and
/// underscores, within the bounded length.
fn sanitize_name(name: &str) -> R<String> {
    if name.is_empty()
        || name.len() > 96
        || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("The name may carry letters, digits, dashes and underscores only".into());
    }
    Ok(name.to_string())
}

fn find_scene(scenes: &SceneSet, target: &str) -> Option<usize> {
    scenes.scenes.iter().position(|s| s.name == target)
}

fn audio_track_index(track: u64) -> R<usize> {
    usize::try_from(track.checked_sub(1).ok_or("Audio tracks are numbered from 1")?)
        .ok()
        .filter(|i| *i < AUDIO_TRACKS)
        .ok_or_else(|| format!("The studio carries {AUDIO_TRACKS} audio tracks"))
}

fn scenes_json(scenes: &SceneSet) -> Vec<V> {
    scenes
        .scenes
        .iter()
        .enumerate()
        .map(|(index, scene)| {
            json!({
                "name": scene.name,
                "width": scene.width,
                "height": scene.height,
                "active": index == scenes.active,
                "layers": scene.layers.iter().map(|layer| json!({
                    "name": layer.name,
                    "source": layer.source.id,
                    "kind": layer.source.kind.name(),
                    "width": layer.transform.width,
                    "height": layer.transform.height,
                    "visible": layer.visible,
                })).collect::<Vec<_>>(),
            })
        })
        .collect()
}

fn audio_json(audio: &[AudioTrackState]) -> Vec<V> {
    audio
        .iter()
        .enumerate()
        .map(|(index, track)| {
            json!({"track": index + 1, "muted": track.muted, "gain_db": track.gain_db})
        })
        .collect()
}

fn replay_json(st: &StudioState) -> V {
    let window = st.replay.inspect();
    json!({
        "mode": window.mode.label(),
        "retention_ms": st.replay_config.retention_ms(),
        "budget_bytes": st.replay_config.budget_bytes(),
        "packet_count": window.packet_count,
        "resident_bytes": window.resident_bytes,
        "headroom": window.headroom,
        "oldest_pts_ms": window.oldest_pts_ms,
        "newest_pts_ms": window.newest_pts_ms,
        "span_ms": window.span_ms,
    })
}

fn playbooks_json() -> Vec<V> {
    let mut names = Vec::new();
    if let Ok(entries) = fs::read_dir(playbook_dir()) {
        for entry in entries.flatten() {
            if names.len() >= PLAYBOOK_LISTING {
                break;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".md") {
                names.push(json!({"name": name}));
            }
        }
    }
    names
}

/// The receipt of one saved clip: what was asked for and what arrived.
fn clip_receipt(
    clip: &FlushedClip,
    duration_seconds: u64,
    canvas: Option<(u64, u64)>,
    grown: bool,
) -> V {
    json!({
        "format": "rcclip 1",
        "mode": clip.mode.label(),
        "requested_duration_seconds": duration_seconds,
        "canvas_width": canvas.map(|c| c.0),
        "canvas_height": canvas.map(|c| c.1),
        "retention_grown": grown,
        "start_ms": clip.start_ms,
        "end_ms": clip.end_ms,
        "requested_start_ms": clip.requested_start_ms,
        "requested_end_ms": clip.requested_end_ms,
        "duration_ms": clip.duration_ms,
        "byte_count": clip.byte_count,
        "packet_count": clip.packet_count,
        "video_packet_count": clip.video_packet_count,
        "audio_packet_count": clip.audio_packet_count,
        "starts_at_keyframe": clip.starts_at_keyframe,
        "front_trimmed": clip.front_trimmed,
        "extended_by_ms": clip.extended_by_ms,
    })
}

/// Write one saved clip: a bounded header record followed by the packets,
/// each with its kind, timestamp and length. The ring's byte budget bounds
/// the whole file.
fn write_clip(
    path: &Path,
    clip: &FlushedClip,
    duration_seconds: u64,
    canvas: Option<(u64, u64)>,
    grown: bool,
) -> R<()> {
    let header = clip_receipt(clip, duration_seconds, canvas, grown).to_string();
    let mut out = Vec::with_capacity(
        header.len() + clip.byte_count as usize + 16 * clip.packets.len() + 8,
    );
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for packet in &clip.packets {
        out.push(packet.kind as u8);
        out.extend_from_slice(&packet.pts_ms.to_le_bytes());
        out.extend_from_slice(&(packet.bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&packet.bytes);
    }
    fs::write(path, &out).s()?;
    Ok(())
}

impl Studio {
    fn lock(&self) -> std::sync::MutexGuard<'_, StudioState> {
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn log(&self, st: &mut StudioState, kind: &str, detail: &str) {
        st.events.push_back(StudioEvent {
            seq: st.next_seq,
            at_ms: now_ms(),
            kind: kind.to_string(),
            detail: detail.to_string(),
        });
        st.next_seq += 1;
        while st.events.len() > EVENT_HISTORY {
            st.events.pop_front();
        }
    }

    fn status(&self) -> R<V> {
        let st = self.lock();
        let capture = match &st.capture {
            Some(running) => json!({
                "running": true,
                "name": running.name,
                "mode": "Studio",
                "elapsed_ms": running.handle.elapsed().as_millis() as u64,
                "frames": running.handle.frames(),
            }),
            None => json!({"running": false}),
        };
        Ok(json!({
            "capture": capture,
            "scene": {
                "active": st.scenes.active,
                "name": st.scenes.active_scene().map(|s| s.name.clone()).unwrap_or_default(),
                "count": st.scenes.scenes.len(),
                "scenes": scenes_json(&st.scenes),
            },
            "audio_tracks": audio_json(&st.audio),
            "encoder": {"codec": st.profile.codec, "preference": st.profile.preference},
            "replay": replay_json(&st),
            "playbooks": playbooks_json(),
            "events": {"count": st.events.len(), "next_seq": st.next_seq},
        }))
    }

    fn capture_start(&self, name: Option<&str>, scene: Option<&str>) -> R<V> {
        let mut st = self.lock();
        if st.capture.is_some() {
            return Err("A capture is already running".into());
        }
        if let Some(target) = scene {
            let index = find_scene(&st.scenes, target)
                .ok_or_else(|| format!("The scene '{target}' does not exist"))?;
            st.scenes.active = index;
        }
        let name = match name {
            Some(name) => sanitize_name(name)?,
            None => format!("studio-capture-{}", st.next_seq),
        };
        let scene_name = st
            .scenes
            .active_scene()
            .map(|s| s.name.clone())
            .unwrap_or_default();
        let out_dir = home().join("captures");
        fs::create_dir_all(&out_dir).s()?;
        let mut settings = st.settings.clone();
        settings.studio.encoder = match st.profile.preference.as_str() {
            "software" => EncoderPreference::Software,
            "hardware" => EncoderPreference::Hardware,
            _ => EncoderPreference::Auto,
        };
        let handle =
            capture_engine::start_capture(EngineMode::Studio, &settings, &out_dir, &name)?;
        st.capture = Some(RunningCapture {
            handle,
            name: name.clone(),
        });
        self.log(
            &mut st,
            "capture_started",
            &format!("name={name} mode=Studio scene={scene_name}"),
        );
        Ok(json!({
            "running": true,
            "name": name,
            "mode": "Studio",
            "scene": scene_name,
            "output_directory": out_dir.display().to_string(),
        }))
    }

    fn capture_stop(&self) -> R<V> {
        let mut st = self.lock();
        let running = st.capture.take().ok_or("No capture is running")?;
        match running.handle.stop() {
            Ok(summary) => {
                self.log(
                    &mut st,
                    "capture_stopped",
                    &format!(
                        "name={} frames={} duration_ms={} output={}",
                        running.name,
                        summary.frames,
                        summary.duration_ms,
                        summary.output.display()
                    ),
                );
                Ok(json!({
                    "stopped": true,
                    "name": running.name,
                    "output": summary.output.display().to_string(),
                    "frames": summary.frames,
                    "duration_ms": summary.duration_ms,
                    "backend": summary.backend,
                }))
            }
            Err(e) => {
                self.log(
                    &mut st,
                    "capture_stopped",
                    &format!("name={} result=failed: {e}", running.name),
                );
                Err(e)
            }
        }
    }

    fn scene_switch(&self, target: &str) -> R<V> {
        let mut st = self.lock();
        let index = match target.parse::<usize>() {
            Ok(i) if i < st.scenes.scenes.len() => i,
            Ok(_) => {
                return Err(format!("The scene set holds {} scenes", st.scenes.scenes.len()))
            }
            Err(_) => find_scene(&st.scenes, target)
                .ok_or_else(|| format!("The scene '{target}' does not exist"))?,
        };
        st.scenes.active = index;
        let name = st.scenes.scenes[index].name.clone();
        st.scenes.save()?;
        self.log(&mut st, "scene_switched", &format!("index={index} name={name}"));
        Ok(json!({"active": index, "name": name, "count": st.scenes.scenes.len()}))
    }

    fn scene_new(&self, name: &str, width: Option<u64>, height: Option<u64>) -> R<V> {
        let mut st = self.lock();
        if st.scenes.scenes.len() >= 64 {
            return Err("The scene set carries at most 64 scenes".into());
        }
        let name = sanitize_name(name)?;
        let (width, height) = match (width, height) {
            (Some(w), Some(h)) => (w, h),
            (None, None) => {
                let scene =
                    st.scenes.active_scene().ok_or("The scene set holds no active scene")?;
                (scene.width as u64, scene.height as u64)
            }
            _ => return Err("Provide both a width and a height, or neither".into()),
        };
        if !(16..=8192).contains(&width) || !(16..=8192).contains(&height) {
            return Err("The canvas must sit between 16 and 8192 pixels".into());
        }
        if width % 2 != 0 || height % 2 != 0 {
            return Err("The canvas extents must be even".into());
        }
        if st.scenes.scenes.iter().any(|s| s.name == name) {
            return Err(format!("The scene '{name}' already exists"));
        }
        let mut scene = Scene::new(&name, width as u32, height as u32);
        scene.layers.push(Layer::full_canvas(
            "Backdrop",
            SourceSpec {
                kind: SourceKind::Color,
                id: "color".into(),
            },
            width as u32,
            height as u32,
        ));
        scene.validate()?;
        st.scenes.scenes.push(scene);
        st.scenes.active = st.scenes.scenes.len() - 1;
        st.scenes.save()?;
        self.log(
            &mut st,
            "scene_created",
            &format!("name={name} {width}x{height}"),
        );
        Ok(json!({"active": st.scenes.active, "name": name, "width": width, "height": height}))
    }

    fn source_switch(
        &self,
        kind: &str,
        id: Option<&str>,
        layer_name: Option<&str>,
        scene: Option<&str>,
    ) -> R<V> {
        let kind = SourceKind::parse(kind).ok_or_else(|| {
            format!(
                "The source kind '{kind}' is not one of screen, window, camera, microphone, media, sdi or color"
            )
        })?;
        let mut st = self.lock();
        let index = match scene {
            Some(target) => find_scene(&st.scenes, target)
                .ok_or_else(|| format!("The scene '{target}' does not exist"))?,
            None => st.scenes.active,
        };
        if st.scenes.scenes[index].layers.len() >= 256 {
            return Err("The scene carries at most 256 layers".into());
        }
        let id = match id {
            Some(id) => sanitize_name(id)?,
            None => kind.name().to_string(),
        };
        let layer_name = match layer_name {
            Some(name) => sanitize_name(name)?,
            None => kind.name().to_string(),
        };
        let canvas = (st.scenes.scenes[index].width, st.scenes.scenes[index].height);
        let scene_name = st.scenes.scenes[index].name.clone();
        st.scenes.scenes[index].layers.push(Layer::full_canvas(
            &layer_name,
            SourceSpec {
                kind,
                id: id.clone(),
            },
            canvas.0,
            canvas.1,
        ));
        st.scenes.save()?;
        self.log(
            &mut st,
            "source_switched",
            &format!(
                "scene={scene_name} kind={} id={id} layer={layer_name}",
                kind.name()
            ),
        );
        let layers: Vec<V> = st.scenes.scenes[index]
            .layers
            .iter()
            .map(|layer| {
                json!({"name": layer.name, "source": layer.source.id, "kind": layer.source.kind.name()})
            })
            .collect();
        Ok(json!({"scene": scene_name, "layers": layers}))
    }

    fn audio_mute(&self, track: u64, mute: Option<bool>) -> R<V> {
        let mut st = self.lock();
        let index = audio_track_index(track)?;
        st.audio[index].muted = mute.unwrap_or(true);
        let (muted, gain_db) = (st.audio[index].muted, st.audio[index].gain_db);
        self.log(
            &mut st,
            "audio_track_changed",
            &format!("track={track} muted={muted} gain_db={gain_db}"),
        );
        Ok(json!({"track": track, "muted": muted, "gain_db": gain_db}))
    }

    fn audio_gain(&self, track: u64, gain_db: f64) -> R<V> {
        if !gain_db.is_finite() || gain_db < GAIN_MIN_DB || gain_db > GAIN_MAX_DB {
            return Err(format!(
                "The track gain must sit between {GAIN_MIN_DB} and {GAIN_MAX_DB} decibels"
            ));
        }
        let mut st = self.lock();
        let index = audio_track_index(track)?;
        st.audio[index].gain_db = gain_db;
        let (muted, gain_db) = (st.audio[index].muted, st.audio[index].gain_db);
        self.log(
            &mut st,
            "audio_track_changed",
            &format!("track={track} muted={muted} gain_db={gain_db}"),
        );
        Ok(json!({"track": track, "muted": muted, "gain_db": gain_db}))
    }

    fn encode_profile_select(&self, codec: &str, preference: Option<&str>) -> R<V> {
        let codec = codec.to_ascii_lowercase();
        if !CODECS.contains(&codec.as_str()) {
            return Err(format!("The codec '{codec}' is not one of h264, hevc or av1"));
        }
        let mut st = self.lock();
        let preference = match preference.unwrap_or(st.profile.preference.as_str()) {
            p @ ("auto" | "software" | "hardware") => p.to_string(),
            other => {
                return Err(format!(
                    "The encoder preference '{other}' is not one of auto, software or hardware"
                ))
            }
        };
        st.profile = EncodeProfile {
            codec: codec.clone(),
            preference: preference.clone(),
        };
        save_profile(&st.profile)?;
        self.log(
            &mut st,
            "encode_profile_selected",
            &format!("codec={codec} preference={preference}"),
        );
        Ok(json!({"codec": codec, "preference": preference}))
    }

    fn replay_save(
        &self,
        duration_seconds: u64,
        width: Option<u64>,
        height: Option<u64>,
        name: Option<&str>,
    ) -> R<V> {
        if duration_seconds < REPLAY_MIN_SECONDS {
            return Err(format!(
                "A replay clip holds at least {REPLAY_MIN_SECONDS} seconds"
            ));
        }
        if duration_seconds > REPLAY_MAX_SECONDS {
            return Err(format!("A replay clip holds at most {REPLAY_MAX_SECONDS} seconds"));
        }
        let canvas = match (width, height) {
            (Some(w), Some(h)) => {
                if w % 2 != 0 || h % 2 != 0 {
                    return Err("The clip canvas must have even extents".into());
                }
                if !(16..=8192).contains(&w) || !(16..=8192).contains(&h) {
                    return Err("The clip canvas must sit between 16 and 8192 pixels".into());
                }
                Some((w, h))
            }
            (None, None) => None,
            _ => return Err("Provide both a width and a height, or neither".into()),
        };
        let window_ms = duration_seconds.saturating_mul(1000);
        let mut st = self.lock();
        // A clip longer than the ring's window grows the window first: the
        // retained packets move to the larger ring untouched.
        let grown = if st.replay_config.retention_ms() < window_ms {
            let drained = st.replay.flush_all();
            let config = ReplayConfig::new(CaptureMode::Professional, window_ms, DEFAULT_BUDGET_BYTES)
                .map_err(|e| e.to_string())?;
            let mut ring = ReplayBuffer::new(config);
            for packet in drained.packets {
                let _ = ring.push(packet);
            }
            st.replay = ring;
            st.replay_config = config;
            true
        } else {
            false
        };
        let end_ms = st.replay.newest_pts_ms();
        let clip = st.replay.flush(end_ms, window_ms).map_err(|e| e.to_string())?;
        let dir = home().join("replay-clips");
        fs::create_dir_all(&dir).s()?;
        let file_name = match name {
            Some(name) => format!("{}.rcclip", sanitize_name(name)?),
            None => format!("replay-{}.rcclip", now_ms()),
        };
        let path = dir.join(file_name);
        write_clip(&path, &clip, duration_seconds, canvas, grown)?;
        let mut receipt = clip_receipt(&clip, duration_seconds, canvas, grown);
        receipt["saved"] = json!(path.display().to_string());
        let detail = format!(
            "path={} packets={} bytes={} duration_ms={} grown={grown}",
            path.display(),
            receipt["packet_count"],
            receipt["byte_count"],
            clip.duration_ms
        );
        self.log(&mut st, "replay_saved", &detail);
        Ok(receipt)
    }

    fn export(&self) -> R<V> {
        let bundle = {
            let st = self.lock();
            json!({
                "format": "studio-export 1",
                "exported_at_ms": now_ms(),
                "scenes": scenes_json(&st.scenes),
                "audio_tracks": audio_json(&st.audio),
                "encoder": {"codec": st.profile.codec, "preference": st.profile.preference},
                "replay": replay_json(&st),
                "playbooks": playbooks_json(),
            })
        };
        let text = serde_json::to_string_pretty(&bundle).map_err(|e| e.to_string())?;
        let dir = home().join("studio-exports");
        fs::create_dir_all(&dir).s()?;
        let path = dir.join(format!("studio-export-{}.json", now_ms()));
        fs::write(&path, &text).s()?;
        let sha = format!("{:x}", Sha256::digest(text.as_bytes()));
        {
            let mut st = self.lock();
            self.log(
                &mut st,
                "studio_exported",
                &format!("path={} sha256={sha}", path.display()),
            );
        }
        Ok(json!({"exported": path.display().to_string(), "sha256": sha, "bytes": text.len()}))
    }

    fn run_playbook(&self, name: &str) -> R<V> {
        let stem = name.strip_suffix(".md").unwrap_or(name);
        let stem = sanitize_name(stem)?;
        let path = playbook_dir().join(format!("{stem}.md"));
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("The playbook '{stem}' was not found: {e}"))?;
        if text.len() > MAX_PLAYBOOK_BYTES {
            return Err(format!("The playbook exceeds the {MAX_PLAYBOOK_BYTES}-byte bound"));
        }
        let playbook = Playbook::parse(&text).map_err(|e| e.to_string())?;
        let (scene, running, codec) = {
            let st = self.lock();
            (
                st.scenes
                    .active_scene()
                    .map(|s| s.name.clone())
                    .unwrap_or_default(),
                st.capture.is_some(),
                st.profile.codec.clone(),
            )
        };
        let mut variables = VariableTable::new();
        let _ = variables.insert("scene", PlaybookValue::Str(scene));
        let _ = variables.insert("capture.running", PlaybookValue::Bool(running));
        let _ = variables.insert("encoder.codec", PlaybookValue::Str(codec));
        let report = capture_playbooks::run(&playbook, &variables, self)
            .map_err(|e| e.to_string())?;
        let value = json!({
            "playbook": report.playbook,
            "triggers_fired": report.triggers_fired,
            "actions_run": report.actions_run,
            "failures": report.failures.iter().map(|f| json!({"line": f.line, "command": f.command, "error": f.error})).collect::<Vec<_>>(),
        });
        {
            let mut st = self.lock();
            self.log(
                &mut st,
                "playbook_ran",
                &format!(
                    "name={stem} actions={} triggers={} failures={}",
                    report.actions_run,
                    report.triggers_fired.len(),
                    report.failures.len()
                ),
            );
        }
        Ok(value)
    }

    fn events(&self) -> V {
        let st = self.lock();
        json!({
            "events": st.events.iter().map(|e| e.to_json()).collect::<Vec<_>>(),
            "count": st.events.len(),
            "next_seq": st.next_seq,
        })
    }

    fn events_after(&self, after: Option<u64>, limit: Option<u64>) -> R<V> {
        let st = self.lock();
        let after = after.unwrap_or(0);
        let limit = limit.unwrap_or(50).min(EVENT_HISTORY as u64) as usize;
        let events: Vec<V> = st
            .events
            .iter()
            .filter(|e| e.seq > after)
            .take(limit)
            .map(|e| e.to_json())
            .collect();
        Ok(json!({"events": events, "count": st.events.len(), "next_seq": st.next_seq}))
    }

    /// Run one studio command by name. The RPC dispatch surface and the
    /// playbook runner share this router, so a playbook drives the product
    /// exactly as a controller does.
    fn command(&self, name: &str, arguments: &[(String, String)]) -> R<V> {
        let find = |key: &str| {
            arguments
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
        };
        let required = |key: &str| {
            find(key)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| format!("Provide {key}"))
        };
        let count = |key: &str| {
            find(key)
                .and_then(|v| v.parse::<u64>().ok())
                .ok_or_else(|| format!("Provide {key}"))
        };
        match name {
            "capture_start" => self.capture_start(find("name"), find("scene")),
            "capture_stop" => self.capture_stop(),
            "scene_switch" => self.scene_switch(required("scene")?),
            "scene_new" => self.scene_new(
                required("name")?,
                find("width").and_then(|v| v.parse().ok()),
                find("height").and_then(|v| v.parse().ok()),
            ),
            "source_switch" => self.source_switch(required("kind")?, find("id"), find("layer"), find("scene")),
            "audio_mute" => {
                let mute = match find("mute") {
                    None => None,
                    Some("true") => Some(true),
                    Some("false") => Some(false),
                    Some(other) => {
                        return Err(format!("The mute flag '{other}' is not true or false"))
                    }
                };
                self.audio_mute(count("track")?, mute)
            }
            "audio_gain" => {
                let gain = find("gain_db")
                    .and_then(|v| v.parse::<f64>().ok())
                    .ok_or("Provide gain_db")?;
                self.audio_gain(count("track")?, gain)
            }
            "encode_profile" => self.encode_profile_select(required("codec")?, find("preference")),
            "replay_save" => self.replay_save(
                count("duration_seconds")?,
                find("width").and_then(|v| v.parse().ok()),
                find("height").and_then(|v| v.parse().ok()),
                find("name"),
            ),
            "studio_export" => self.export(),
            "studio_status" => self.status(),
            "studio_events" => self.events_after(
                find("after").and_then(|v| v.parse().ok()),
                find("limit").and_then(|v| v.parse().ok()),
            ),
            other => Err(format!("The studio does not know the command '{other}'")),
        }
    }
}

impl ActionExecutor for Studio {
    fn execute(&self, action: &Action, _variables: &VariableTable) -> Result<(), String> {
        self.command(&action.command, &action.arguments).map(|_| ())
    }
}

#[derive(Default)]
pub struct State {
    pub key: String,
    server: Option<net::Server>,
    shared: Arc<Desktop>,
    bind: String,
    /// Port chosen for the headless server (--serve [port] or the Connections Serve button).
    bind_port: Option<u16>,
}
#[derive(Default)]
struct Desktop {
    jobs: Mutex<Vec<Job>>,
    cfg: Mutex<Option<Config>>,
    tx: Mutex<Option<mpsc::Sender<Job>>>,
    changed: Mutex<Option<Config>>,
    studio: Studio,
}
impl State {
    /// Start the headless server on the given port (None keeps 18767) and return its state and job channel.
    /// Uses the same setup as --serve; dropping the returned state stops the server.
    pub fn start_headless(port: Option<u16>) -> R<(State, mpsc::Receiver<Job>)> {
        let c = Config::load();
        if !c.mcp {
            return Err("Enable MCP in Connections first".into());
        }
        let mut s = State::default();
        s.bind_port = port;
        s.update(&crate::queue::history());
        let (tx, rx) = mpsc::channel();
        let address = s.configure(&c, tx);
        if !address.starts_with("http") {
            return Err(address);
        }
        Ok((s, rx))
    }
    pub fn address(&self) -> String {
        self.bind.split(' ').next().unwrap_or("").to_owned()
    }
    pub fn busy(&self) -> bool {
        self.shared.jobs.lock().unwrap().iter().any(Job::active)
    }
    pub fn update(&self, jobs: &[Job]) {
        *self.shared.jobs.lock().unwrap() = jobs.to_vec()
    }
    pub fn changed(&self) -> Option<Config> {
        self.shared.changed.lock().unwrap().take()
    }
    pub fn configure(&mut self, cfg: &Config, tx: mpsc::Sender<Job>) -> String {
        *self.shared.tx.lock().unwrap() = Some(tx);
        *self.shared.cfg.lock().unwrap() = Some(cfg.clone());
        self.set(cfg.mcp)
    }
    pub fn set(&mut self, on: bool) -> String {
        let cfg = self
            .shared
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        if !on {
            self.server = None;
            self.bind.clear();
            self.key.clear();
            return "Off   /   Enable MCP and apply to start".into();
        }
        let ip = if cfg.share {
            match net::overlay() {
                Some(i) => Some(i),
                None => {
                    self.server = None;
                    return "Tailscale unavailable. Disable remote access and retry.".into();
                }
            }
        } else {
            None
        };
        let host = ip.unwrap_or(std::net::Ipv4Addr::LOCALHOST);
        let port = if cfg!(test) {
            match std::net::TcpListener::bind((host, 0)).and_then(|s|s.local_addr()) {
                Ok(s) => s.port(),
                Err(e) => return format!("MCP unavailable. {e}"),
            }
        } else {
            self.bind_port.unwrap_or(18767)
        };
        let address = format!("http://{host}:{port}/mcp");
        let tag = format!("{address} {}", cfg.advertise);
        if self.server.is_some() && self.bind == tag {
            return address;
        }
        self.server = None;
        if let Err(e) = fs::create_dir_all(home()) {
            return e.to_string();
        }
        match net::secret(&home().join("harness-v2.key")).and_then(|key| {
            self.key = key;
            net::listen(
                self.shared.clone(),
                &self.key,
                port,
                ip,
                cfg.advertise && cfg.share,
            )
        }) {
            Ok(s) => {
                self.server = Some(s);
                self.bind = tag;
                address
            }
            Err(e) => format!("MCP unavailable. {e}"),
        }
    }
}
fn inspect(p: &Path) -> R<V> {
    let i = match media::probe(p) {
        Ok(i)=>i,
        Err(e)=>return crate::queue::source_metadata(p).map_err(|_|e),
    };
    Ok(
        json!({"width":i.size.0,"height":i.size.1,"duration":i.ticks as f64/1e7,"frame_rate":[i.fps.0,i.fps.1],"pixel_aspect":[i.par.0,i.par.1],"video":if i.video==0x34363248{"h264".into()}else{format!("{:08x}",i.video)},"audio":if i.audio==0x1610{"aac".into()}else{format!("{:08x}",i.audio)}}),
    )
}
fn settings(c: &Config) -> V {
    json!({"movie_folder_selected":!c.dest.is_empty(),"height":c.height,"bitrate":c.quality.rate(),"cleanup":c.quality.texture(),"hardware":c.hw,"auto_start":c.auto,"eject":c.eject,"engine":if c.queen{"queen"}else if c.remote{if c.ai=="@paired"{"realesrgan"}else{"exchange"}}else if c.detail{"adaptive"}else{"standard"},"device":c.device,"intake":!c.watch.is_empty(),"tailscale":c.share,"discovery":c.advertise,"worker_paired":home().join("worker.peer").is_file()})
}
fn change(c: &mut Config, x: &V) -> R<()> {
    c.quality = crate::quality::Quality::parse(
        x["bitrate"].as_str().unwrap_or(c.quality.rate()),
        x["cleanup"].as_str().unwrap_or(c.quality.texture()),
    )?;
    if !x["height"].is_null() {
        c.height = match number(x, "height")? {
            0 => 0,
            1080 => 1080,
            2160 => 2160,
            _ => return Err("Height must be 0, 1080 or 2160".into()),
        }
    }
    if let Some(v) = x["hardware"].as_bool() {
        c.hw = v
    }
    if let Some(mode) = x["engine"].as_str() {
        if !matches!(mode, "queen" | "standard" | "adaptive" | "exchange" | "realesrgan") {
            return Err("Unknown processing mode".into());
        }
        c.queen = mode == "queen";
        if c.queen && x["height"].is_null() && c.height == 0 {
            c.height = 1080;
        }
        c.detail = mode == "adaptive";
        c.remote = matches!(mode, "realesrgan" | "exchange");
        if mode == "realesrgan" {
            net::Client::load(&home().join("worker.peer"))?;
            c.ai = "@paired".into()
        }
        if mode == "exchange" && (c.ai.is_empty() || c.ai == "@paired") {
            return Err("Choose an exchange folder in Connections".into());
        }
    }
    if let Some(device) = x["device"].as_str() {
        if !matches!(device, "cpu" | "cuda:0" | "cuda:1") {
            return Err("Choose CPU, CUDA 0 or CUDA 1".into());
        }
        c.device = device.into()
    }
    c.validate()
}
fn drive(x: &V) -> R<disc::Drive> {
    let id = field(x, "drive_id")?;
    disc::drives()
        .into_iter()
        .find(|d| d.root.to_string_lossy() == id && !d.key.is_empty())
        .ok_or("Drive has no recognized movie".into())
}
fn record(j: &Job) -> V {
    json!({"job_id":j.id,"name":j.title(),"phase":j.phase,"paused":j.paused.load(Ordering::Relaxed),"progress":j.pct,"message":j.note,"feature_count":j.options.len(),"feature":j.pick+1,"exchange_job":j.remote_id,"output_available":j.phase=="Saved","recovery_preview":j.recovery_preview().is_some()})
}
impl Desktop {
    fn start(&self, mut job: Job, c: Config, approved: bool) -> R<V> {
        c.validate()?;
        let tx = self
            .tx
            .lock()
            .unwrap()
            .clone()
            .ok_or("Open Disc Library to process movies")?;
        let mut jobs = self.jobs.lock().unwrap();
        if jobs.iter().filter(|j| j.active()).count() >= 24 {
            return Err("Queue full".into());
        }
        if jobs
            .iter()
            .any(|j| j.active() && j.source == job.source && j.ready.as_os_str().is_empty())
        {
            return Err("Source already queued".into());
        }
          job.trigger=if approved {"harness_retry"} else {"harness"};
        job.manual = Arc::new(AtomicBool::new(false));
        job.stop = Arc::new(AtomicBool::new(false));
        job.paused = Arc::new(AtomicBool::new(false));
        job.phase = "Scanning".into();
        job.note = "Requested through MCP".into();
        let result = record(&job);
        jobs.retain(|j| j.id != job.id);
        jobs.insert(0, job.clone());
        tx.send(job.clone()).s()?;
        job.spawn(tx, c, approved);
        Ok(result)
    }
}
impl App for Desktop {
    fn name(&self) -> &str {
        "disc-library"
    }
    fn root(&self) -> PathBuf {
        home().join("mcp")
    }
    fn queue(&self) -> V {
        let jobs = self.jobs.lock().unwrap();
        V::Array(jobs.iter().map(|j| {
            let mut value = record(j);
            value["needs_review"] = json!(j.needs_review(&jobs));
            if let Some(done) = j.resolved_menu(&jobs) { value["resolved_by"] = json!(done.id); }
            value
        }).collect())
    }
    fn events(&self) -> V {
        self.studio.events()
    }
    fn tools(&self) -> Vec<V> {
        vec![tool("movie_queue","Read totals and IDs of pending exchange jobs.",""),
 tool("list_drives","List optical drives and recognized movie labels.",""),
 tool("scan_disc","Read DVD program chains or Blu-ray playlists. Features are numbered from one.","drive_id"),
 tool("start_conversion","Give exactly one upload_id or drive_id. Optional 1-based feature for known disc layouts. Height 0, 1080 or 2160. Saves only inside the user's chosen movie folder.","upload_id? drive_id? title? feature?:n height?:n engine?:standard|adaptive|queen|realesrgan|exchange bitrate?:normal|high|maximum cleanup?:off|balanced|grain device?:cpu|cuda:0|cuda:1 hardware?:b"),
 tool("request_upscale","Render a finalized upload via the paired RealESRGAN worker or local adaptive scaling. Height 1080 or 2160.","upload_id height:n title? engine?:adaptive|realesrgan|exchange device?:cpu|cuda:0|cuda:1 bitrate?:normal|high|maximum cleanup?:off|balanced|grain"),
 tool("disc_programs","List programs for a DVD set, names, chapter counts and verified output IDs for validate_output and download_video.","job_id"),
 tool("review_job","Confirm or retry a job. For multi-title AI DVD review, pass programs as a JSON string with tv (boolean), show, season, first, and items in order. Each item specifies title (listed number), name for a film, optional ranges such as 1-3,4-6. Omitted titles are skipped.","job_id title? feature?:n upload_id? programs?"),
 tool("dvd_recovery_info","Read gap locations, approximate times and official clip search queries for an incomplete DVD. A web-enabled agent can use the queries to look for matching scenes.","job_id"),
 tool("disc_reliability","Read per-disc automation totals and recurring failure categories without paths, titles or tokens.",""),
 tool("get_configuration","Inspect applied settings without reading secrets or directory paths.",""),
 tool("set_configuration","Change encoding preferences while the queue is idle. Output, sharing, pairing and disc automation stay under user control.","height?:n engine?:standard|adaptive|queen|realesrgan|exchange bitrate?:normal|high|maximum cleanup?:off|balanced|grain hardware?:b device?:cpu|cuda:0|cuda:1"),
 tool("discover_services","Browse DNS-SD peers for 3 seconds. Results are untrusted until paired.",""),
 tool("plan_dvd_restoration","Ask the local configured AI for a numeric DVD filter plan. measurements is a JSON object string with ordered p10,p50,p90 triples for YLOW,YAVG,YHIGH,UAVG,VAVG,SATAVG,YDIF. No video upload.","height:n wide:b cleanup:off|balanced|grain measurements"),
 tool("probe_worker","Negotiate capabilities with the paired worker now.",""),
 tool("studio_status","Read the capture studio: the running capture, the scene set, the audio mixer, the encode profile, the replay ring and the event count.",""),
 tool("capture_start","Start a studio capture. Optional name for the recording and scene to make live.","name? scene?"),
 tool("capture_stop","Stop the running capture and report what it produced.",""),
 tool("scene_switch","Make a scene live by name or by 0-based index.","scene"),
 tool("scene_new","Create a scene and make it live. Width and height are even pixels between 16 and 8192; omit both to reuse the live canvas.","name width?:n height?:n"),
 tool("source_switch","Add a full-canvas layer reading one source kind on top of a scene, making it the live picture.","kind:screen|window|camera|microphone|media|sdi|color id? layer? scene?"),
 tool("audio_mute","Mute or unmute one audio track. Tracks are numbered from 1.","track:n mute?:b"),
 tool("audio_gain","Set one audio track's gain in decibels, a number between -60 and 24.","track:n gain_db"),
 tool("encode_profile","Select the encode profile: the codec and the encoder preference the next capture records with.","codec:h264|hevc|av1 preference?:auto|software|hardware"),
 tool("replay_save","Save the replay ring as a clip. Duration runs from 30 seconds to 86400 and grows the ring window when needed; width and height resize the clip canvas.","duration_seconds:n width?:n height?:n name?"),
 tool("studio_export","Write the studio configuration - scenes, mixer, profile, ring and playbook list - to a file.",""),
 tool("playbook_run","Run a capture playbook by file name from the playbooks folder.","name"),
 tool("studio_events","Read recent structured studio events. After filters by sequence number.","after?:n limit?:n"),
 tool("display_list","List every display the desktop reports: position in the virtual desktop, reported and physical size, scale, density and the primary flag. A layout path reads a described desktop instead of the live one.","layout?"),
 tool("window_list","List every window the desktop reports with bounds, title, owning display index and visibility.",""),
 tool("capture_select_source","Choose the capture source: auto, primary, all, a display index or a comma list, monitor:N, monitors:N,M or window:ID. The optional region x,y,w,h frames the selection in physical pixels and persists with the choice.","source region?"),
 tool("capture_region_detect","Measure the content region the selection carries. The measured crop removes black borders and stands on its own; with ai standing the adviser tightens it and the proposal stays advisory.","source? ai?:b"),
 tool("capture_region_set","Set the manual capture region as x,y,w,h in physical pixels. An empty region clears it and the selection frames itself.","region"),
 tool("capture_settings","Read the capture settings the product runs with - source, region, region mode, DPI-aware framing - and the command-line, environment, config or GUI layer each came from.","")
 ]
    }
    fn output(&self, id: &str) -> R<PathBuf> {
        let (id,index)=if let Some((parent,k))=id.rsplit_once("-p"){
            (parent,Some(k.parse::<usize>().map_err(|_|"Invalid program number")?))
        }else{(id,None)};
        let list = self.jobs.lock().unwrap();
        let j = list
            .iter()
            .find(|j| j.id == id && j.phase == "Saved")
            .ok_or("Job has no published output")?;
        let p = if let Some(i)=index{j.program_output(i)?}else{j.saved.clone()};
        let cfg = self
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        let settings=crate::library::Settings::load(Path::new(&cfg.dest));
        let resolved=p.canonicalize().s()?;
        if cfg.dest.is_empty() || !p.is_file()
            || !(settings.movies.canonicalize().is_ok_and(|d|resolved.starts_with(d))
                || settings.tv.canonicalize().is_ok_and(|d|resolved.starts_with(d)))
        {
            return Err("Output is outside the currently authorized movie folder".into());
        }
        Ok(p)
    }
    fn dispatch(&self, k: &str, x: &V) -> R<V> {
        let mut c = self
            .cfg
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(Config::load);
        match k {
            "disc_programs"=>{
                let job=self.jobs.lock().unwrap().iter().find(|j|j.id==x["job_id"]).cloned().ok_or("Unknown job")?;
                job.disc_programs()
            }
            "dvd_recovery_info"=>{
                let job=self.jobs.lock().unwrap().iter().find(|j|j.id==x["job_id"]).cloned().ok_or("Unknown job")?;
                job.recovery_info()
            }
            "disc_reliability" => crate::reliability::summary(),
            "movie_queue" => {
                let jobs = self.jobs.lock().unwrap();
                let active = jobs.iter().filter(|j| j.active()).count();
                let saved = jobs.iter().filter(|j| j.phase == "Saved").count();
                Ok(
                    json!({"summary":format!("Active {active}, saved {saved}"),"active":active,"saved":saved,"pending":jobs.iter().filter(|j|j.phase=="Waiting"&&!j.remote_id.is_empty()).map(|j|&j.remote_id).collect::<Vec<_>>()}),
                )
            }
            "list_drives" => Ok(
                json!({"drives":disc::drives().into_iter().map(|d|json!({"drive_id":d.root,"kind":d.kind,"title":crate::queue::lookup(&d.label)})).collect::<Vec<_>>()}),
            ),
            "scan_disc" => {
                let d = drive(x)?;
                let list = disc::scan(&d.root)?;
                Ok(
                    json!({"title":crate::queue::lookup(&d.label),"review":disc::review(&list),"features":list.iter().enumerate().map(|(n,t)|json!({"number":n+1,"label":t.label,"seconds":t.secs,"bytes":t.len(),"manual":t.manual,"aspect":t.edition.as_ref().map(|e|e.aspect())})).collect::<Vec<_>>()}),
                )
            }
            "get_configuration" => {
                let mut v = settings(&c);
                v["settings_locked"] = json!(self.jobs.lock().unwrap().iter().any(Job::active));
                Ok(v)
            }
            "set_configuration" => {
                let jobs = self.jobs.lock().unwrap();
                if jobs.iter().any(Job::active) {
                    return Err("Settings unlock when all jobs finish or stop.".into());
                }
                let mut guard = self.cfg.lock().unwrap();
                let mut c = guard.clone().ok_or("No settings")?;
                change(&mut c, x)?;
                crate::queue::save(&home().join("settings"), &c.data())?;
                *guard = Some(c.clone());
                *self.changed.lock().unwrap() = Some(c.clone());
                Ok(settings(&c))
            }
            "discover_services" => net::discover(),
            "plan_dvd_restoration" => crate::planner::local_plan(x),
            "probe_worker" => net::Client::load(&home().join("worker.peer"))?.negotiate(),
            "list_upscalers" => Ok(
                json!({"local":["standard","adaptive"],"dvd_only":["queen"],"paired":home().join("worker.peer").is_file(),"exchange_configured":!c.ai.is_empty()&&c.ai!="@paired","check_availability":"probe_worker"}),
            ),
            "get_movie_info" => inspect(&net::input(&self.root(), field(x, "upload_id")?)?),
            "validate_output" => inspect(&self.output(field(x, "job_id")?)?),
            "pause_job" | "resume_job" | "cancel_job" => {
                let jobs = self.jobs.lock().unwrap();
                let j = jobs
                    .iter()
                    .find(|j| j.id == x["job_id"] && j.active())
                    .ok_or("No active job with this ID")?;
                j.control(k=="cancel_job",k=="pause_job")?;
                Ok(record(j))
            }
            "start_conversion" | "request_upscale" | "review_job" => {
                let mut x = x.clone();
                if k == "request_upscale" {
                    if x["engine"].is_null() {
                        x["engine"] = json!("realesrgan")
                    }
                    if x["height"] == 0 {
                        return Err("Select HD or 4K".into());
                    }
                }
                change(&mut c, &x)?;
                let mut j = if k == "review_job" {
                    self.jobs
                        .lock()
                        .unwrap()
                        .iter()
                        .find(|j| j.id == x["job_id"] && !j.active() && j.phase != "Saved")
                        .cloned()
                        .ok_or("Choose a review job")?
                } else if !x["drive_id"].is_null() && x["upload_id"].is_null() {
                    let d = drive(&x)?;
                    Job::new(d.root.clone(), Some(d))
                } else if x["drive_id"].is_null() {
                    let mut j = Job::new(net::input(&self.root(), field(&x, "upload_id")?)?, None);
                    j.name.clear();
                    j.label = "Uploaded video".into();
                    j
                } else {
                    return Err("Provide only one source".into());
                };
                if k == "review_job" && x["upload_id"].is_string() {
                    j.source = net::input(&self.root(), field(&x, "upload_id")?)?;
                    j.ready.clear();
                    j.drive = None;
                    j.options.clear();
                    j.pick = 0
                }
                if let Some(title) = x["title"].as_str() {
                    j.name = disc::clean(title);
                    if j.name.is_empty() {
                        return Err("Invalid title".into());
                    }
                }
                if let Some(feature) = x["feature"].as_u64() {
                    j.pick = feature.checked_sub(1).ok_or("First feature is 1")? as usize
                }
                let approved = !j.name.is_empty() && (k == "review_job" || !x["feature"].is_null());
                if c.queen && j.drive.as_ref().is_some_and(|d|d.kind=="DVD") && !x["feature"].is_null()
                {
                    return Err(
                        "The AI DVD mode follows Play on a mounted DVD. Omit the feature override.".into(),
                    );
                }
                if k=="review_job" && j.batch_file().is_file(){
                    if !c.queen||j.drive.is_none(){return Err("DVD sets require the AI DVD mode and the original drive.".into())}
                    if let Some(spec)=x["programs"].as_str(){j.review_programs(spec,&c)?}
                    else if j.pending_batch().is_some(){return Err("Use disc_programs first. Include programs when reviewing this disc.".into())}
                }
                self.start(j, c, approved)
            }
            "studio_status" => self.studio.status(),
            "capture_start" => self.studio.capture_start(
                x["name"].as_str().filter(|v| !v.is_empty()),
                x["scene"].as_str().filter(|v| !v.is_empty()),
            ),
            "capture_stop" => self.studio.capture_stop(),
            "scene_switch" => self.studio.scene_switch(field(x, "scene")?),
            "scene_new" => self.studio.scene_new(
                field(x, "name")?,
                x["width"].as_u64(),
                x["height"].as_u64(),
            ),
            "source_switch" => self.studio.source_switch(
                field(x, "kind")?,
                x["id"].as_str().filter(|v| !v.is_empty()),
                x["layer"].as_str().filter(|v| !v.is_empty()),
                x["scene"].as_str().filter(|v| !v.is_empty()),
            ),
            "audio_mute" => self.studio.audio_mute(number(x, "track")?, x["mute"].as_bool()),
            "audio_gain" => {
                let gain = x["gain_db"]
                    .as_str()
                    .and_then(|v| v.parse::<f64>().ok())
                    .ok_or("Provide the track gain")?;
                self.studio.audio_gain(number(x, "track")?, gain)
            }
            "encode_profile" => self
                .studio
                .encode_profile_select(field(x, "codec")?, x["preference"].as_str()),
            "replay_save" => self.studio.replay_save(
                number(x, "duration_seconds")?,
                x["width"].as_u64(),
                x["height"].as_u64(),
                x["name"].as_str().filter(|v| !v.is_empty()),
            ),
            "studio_export" => self.studio.export(),
            "playbook_run" => self.studio.run_playbook(field(x, "name")?),
            "studio_events" => self.studio.events_after(x["after"].as_u64(), x["limit"].as_u64()),
            "display_list" => {
                let registry = crate::capture_select::load_registry();
                let dpi_framing = crate::capture_select::capture_setting(
                    &registry,
                    crate::capture_select::DPI_FRAMING_KEY,
                )
                .0
                .as_bool()
                .unwrap_or(true);
                let displays = match x["layout"].as_str().map(str::trim).filter(|v| !v.is_empty()) {
                    Some(path) => crate::capture_select::read_layout(std::path::Path::new(path))?,
                    None => crate::capture_select::list_displays(),
                };
                Ok(
                    json!({"displays":displays.iter().map(|d|d.to_json(dpi_framing)).collect::<Vec<_>>()}),
                )
            }
            "window_list" => Ok(
                json!({"windows":crate::capture_select::list_windows().iter().map(crate::capture_select::WindowRecord::to_json).collect::<Vec<_>>()}),
            ),
            "capture_select_source" => {
                let selection = crate::capture_select::SourceSelection::parse(field(x, "source")?)?;
                let mut registry = crate::capture_select::load_registry();
                crate::capture_select::set_setting(
                    &mut registry,
                    crate::capture_select::SOURCE_KEY,
                    &selection.serialize(),
                )?;
                if let Some(region) = x["region"].as_str().map(str::trim).filter(|v| !v.is_empty()) {
                    let (x0, y0, width, height) = crate::capture_select::parse_region(region)?;
                    crate::capture_select::set_setting(
                        &mut registry,
                        crate::capture_select::REGION_KEY,
                        &format!("{x0},{y0},{width},{height}"),
                    )?;
                }
                Ok(crate::capture_select::load_capture_settings(&registry)?.to_json())
            }
            "capture_region_detect" => {
                let registry = crate::capture_select::load_registry();
                let settings = crate::capture_select::load_capture_settings(&registry)?;
                let selection = match x["source"].as_str().map(str::trim).filter(|v| !v.is_empty())
                {
                    Some(spec) => crate::capture_select::SourceSelection::parse(spec)?,
                    None => settings.source.clone(),
                };
                let assist = x["ai"].as_bool().unwrap_or(true);
                let displays = crate::capture_select::list_displays();
                let windows = crate::capture_select::list_windows();
                let resolved = crate::capture_select::resolve_selection(
                    &selection,
                    &displays,
                    &windows,
                    settings.region,
                    settings.dpi_framing,
                )?;
                let frame = crate::capture_select::grab_frame(&resolved.grab)?;
                let detection = crate::capture_select::detect_region(&frame, assist)?;
                let mut value = detection.to_json();
                value["resolved"] = resolved.to_json();
                Ok(value)
            }
            "capture_region_set" => {
                let region = x["region"].as_str().unwrap_or("").trim();
                let mut registry = crate::capture_select::load_registry();
                if region.is_empty() {
                    crate::capture_select::set_setting(
                        &mut registry,
                        crate::capture_select::REGION_KEY,
                        "",
                    )?;
                } else {
                    let (x0, y0, width, height) = crate::capture_select::parse_region(region)?;
                    crate::capture_select::set_setting(
                        &mut registry,
                        crate::capture_select::REGION_KEY,
                        &format!("{x0},{y0},{width},{height}"),
                    )?;
                }
                Ok(crate::capture_select::load_capture_settings(&registry)?.to_json())
            }
            "capture_settings" => {
                let registry = crate::capture_select::load_registry();
                Ok(crate::capture_select::load_capture_settings(&registry)?.to_json())
            }
            _ => Err("Unknown action".into()),
        }
    }
}

pub fn headless(port: Option<u64>) -> R<()> {
    let (s, rx) = State::start_headless(port.map(|p| p as u16))?;
    let mut queue = crate::queue::history();
    println!("{}", s.address());
    let mut sync=Instant::now();
    loop {
        if sync.elapsed()>=Duration::from_secs(2){
            sync=Instant::now();
            if crate::queue::sync_saved(&mut queue){s.update(&queue)}
        }
        if let Ok(j) = rx.recv_timeout(Duration::from_millis(100)) {
            if let Some(previous) = queue.iter_mut().find(|x| x.id == j.id) {
                *previous = j
            } else {
                queue.insert(0, j)
            }
            s.update(&queue)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "Needs dedicated DISC_LIBRARY_DATA for settings"]
    fn settings_grid() {
        assert!(std::env::var_os("DISC_LIBRARY_DATA").is_some());
        fs::create_dir_all(home()).unwrap();
        let mut base=Config::load();
        base.dest=home().join("Movies").display().to_string();
        base.ai=home().join("Exchange").display().to_string();
        base.watch=home().join("Inbox").display().to_string();
        let mut count=0;
        for engine in ["standard","adaptive","queen","exchange"] {
            for height in [0,1080,2160] {
                for bitrate in crate::quality::RATES {
                    for cleanup in crate::quality::TEXTURES {
                        for hardware in [true,false] {
                            for device in ["cpu","cuda:0","cuda:1"] {
                                let mut c=base.clone();
                                let args=json!({ "engine":engine, "height":height, "bitrate":bitrate,
                                    "cleanup":cleanup, "hardware":hardware, "device":device });
                                let result=change(&mut c,&args);
                                if height==0 && matches!(engine,"queen"|"exchange"){
                                    assert!(result.is_err());
                                    continue;
                                }
                                result.unwrap();
                                for (key,value) in args.as_object().unwrap(){
                                    assert_eq!(&settings(&c)[key], value);
                                }
                                count+=1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(count,540);
        for mask in 0..32 {
            let mut c=base.clone();
            c.auto=mask&1!=0;
            c.eject=mask&2!=0;
            c.mcp=mask&4!=0;
            c.share=mask&8!=0;
            c.advertise=mask&16!=0;
            crate::queue::save(&home().join("settings"), &c.data()).unwrap();
            assert_eq!(Config::load(),c);
        }
        crate::queue::save(&home().join("settings"),"").unwrap();
        for x in [json!({"height":720}),json!({"device":"gpu"}),json!({"engine":"other"}),
                  json!({"bitrate":"ultra"}),json!({"cleanup":"ultra"})] {
            assert!(change(&mut base.clone(),&x).is_err());
        }
        let d=Desktop::default();
        *d.cfg.lock().unwrap()=Some(base.clone());
        for phase in ["Queued","Scanning","Selecting","DVD menu","Reading","Recovering","Converting","Verifying","Saving","Sending","Checking","Waiting"] {
            *d.jobs.lock().unwrap()=vec![Job{phase:phase.into(),..Default::default()}];
            assert!(d.dispatch("set_configuration",&json!({"height":2160})).is_err());
            assert_eq!(d.cfg.lock().unwrap().as_ref(),Some(&base));
        }
    }
}
