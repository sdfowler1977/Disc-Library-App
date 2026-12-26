//! Caller-facing interfaces used by the desktop, command, and integration surfaces.
extern crate self as disc_library;
pub mod capture_playbooks;
pub mod recording_pause;
pub mod transport_srt;
pub mod stream;
pub mod hotkey_macros;
pub mod layout_scaling;
pub mod memory_budget;
pub mod settings_registry;
pub mod projector_limits;
pub mod denoise_grain;
pub mod streaming_outputs;
pub mod capture_studio_widgets;
pub mod hdr_replay_widgets;
pub mod monitor_picker;
pub mod scaling_widgets;
pub mod studio_mixer_widgets;
pub mod studio_shell;
pub mod scene_transitions;
pub mod timeline_edl;
pub mod multicam_sync;
pub mod quality_guard;
pub mod video_filters;
pub mod studio_audio_mixer;
pub mod proxy_smartrender;
pub mod time_remap;
pub mod keyframe_motion;
pub mod interchange_atoms;
pub mod legacy_intake;
pub mod radio_podcast;
pub mod tape_media;
pub mod vhs_restore;
pub mod vhs_tbc;
pub mod live_chapter_markers;
pub mod media_organizer;
pub mod media_hub;
pub mod motion_graphics;
pub mod audio_codecs;
pub mod audio_restoration;
pub mod tape_audio;
pub mod audio_track_splitter;
pub mod captions_engine;
pub mod disc_mastering;
pub mod disc_filesystem;
pub mod hevc_av1;
pub mod overrides;
pub mod pgs_subtitles;
#[path = "legacy_footage"]
mod hevc_root {
    pub mod hevc;
}
pub mod media_pipeline {
    #[path = "aac.rs"]
    pub mod aac;
    #[path = "aac_lc.rs"]
    pub mod aac_lc;
    #[path = "ac3.rs"]
    pub mod ac3;
    #[path = "analysis.rs"]
    pub mod analysis;
    #[path = "audio_sync.rs"]
    pub mod audio_sync;
    #[path = "cleanup.rs"]
    pub mod cleanup;
    #[path = "color.rs"]
    pub mod color;
    #[path = "compute.rs"]
    pub mod compute;
    #[path = "containers.rs"]
    pub mod containers;
    #[path = "deinterlace.rs"]
    pub mod deinterlace;
    #[path = "ffv1.rs"]
    pub mod ffv1;
    #[path = "h264.rs"]
    pub mod h264;
    #[path = "h264_cabac.rs"]
    pub mod h264_cabac;
    #[path = "h264_deblock.rs"]
    pub mod h264_deblock;
    pub use crate::hevc_root::hevc;
    #[path = "legacy.rs"]
    pub mod legacy;
    #[path = "metadata.rs"]
    pub mod metadata;
    #[path = "mezzanine.rs"]
    pub mod mezzanine;
    #[path = "mkv.rs"]
    pub mod mkv;
    #[path = "mp2.rs"]
    pub mod mp2;
    #[path = "mp4.rs"]
    pub mod mp4;
    #[path = "mpeg2.rs"]
    pub mod mpeg2;
    #[path = "mux.rs"]
    pub mod mux;
    #[path = "opus_celt.rs"]
    pub mod opus_celt;
    #[path = "picture_clock.rs"]
    pub mod picture_clock;
    #[path = "profile.rs"]
    pub mod profile;
    #[path = "prores.rs"]
    pub mod prores;
    #[path = "ps.rs"]
    pub mod ps;
    #[path = "quality.rs"]
    pub mod quality;
    #[path = "scale.rs"]
    pub mod scale;
    #[path = "source.rs"]
    pub mod source;
    #[path = "transport.rs"]
    pub mod transport;
    #[path = "types.rs"]
    pub mod types;
    #[path = "vorbis.rs"]
    pub mod vorbis;
    #[path = "vp8.rs"]
    pub mod vp8;

    #[allow(unused_imports)]
    pub use source::{probe, SourceKind};
    pub use types::{MarkerSpan, MediaTags};

    use compute::ComputeTopology;
    use types::MemoryPolicy;

    /// The active media-pipeline memory policy matching the shared R16 resource mode.
    pub fn active_memory_policy() -> MemoryPolicy {
        match crate::memory_budget::shared_policy().mode {
            crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
            crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
            crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
        }
    }

    /// Discover the host compute topology under the active R16 resource mode,
    /// honoring measured host RAM and any explicit user-configured ceiling.
    pub fn active_topology(accelerators_enabled: bool) -> ComputeTopology {
        let shared = crate::memory_budget::shared_policy();
        let policy = active_memory_policy();
        let ceiling_override = if policy == MemoryPolicy::Yolo {
            None
        } else {
            Some(shared.system_ceiling())
        };
        ComputeTopology::discover_with_memory(
            shared.capacity.system_total,
            ceiling_override,
            policy,
            accelerators_enabled,
        )
    }

    /// A scratch directory for a test, emptied before the test uses it.
    ///
    /// The name carries a stamp, so two test runs on the same machine never
    /// share a directory and one run cannot pull the ground from under
    /// another.
    #[cfg(test)]
    pub(crate) fn scratch_dir(prefix: &str, tag: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("{prefix}-{stamp}-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch");
        dir
    }
}
pub mod render_queue;
pub mod stream_ingest;
#[path = "dvd_nav/title_set.rs"]
pub mod title_set;
pub mod scene_collections;

/// Resolve shortcut profiles identically for live controls and media edits.
/// Run actions in engine order so a macro delay separates the actual actions.
pub fn dispatch_shortcut(
    input: &serde_json::Value,
    mut act: impl FnMut(hotkey_macros::ExpandedAction) -> Result<serde_json::Value, String>,
) -> Result<Vec<serde_json::Value>, String> {
    use hotkey_macros::{Binding, Engine, KeyEvent, KeyStroke, Macro, MacroStep, Operation, Profile};
    let stroke = KeyStroke::parse(input["stroke"].as_str().ok_or("Provide a stroke")?)?;
    let engine = if let Some(path) = input["profile"].as_str() {
        Engine::load(std::path::Path::new(path))?
    } else {
        let mut profile = Profile::default();
        for (key, operation) in input["bindings"].as_object().ok_or("Provide bindings or a profile")? {
            profile.bindings.push(Binding {
                stroke: KeyStroke::parse(key)?,
                operation: Operation::from_json(operation)?,
            });
        }
        if let Some(macros) = input.get("macros") {
            for item in macros.as_array().ok_or("Macros must be an array")? {
                let name = item["name"].as_str().ok_or("Macro needs a name")?.to_string();
                let mut steps = Vec::new();
                for step in item["steps"].as_array().ok_or("Macro needs steps")? {
                    steps.push(MacroStep {
                        delay_ms: step["delay_ms"].as_u64().ok_or("Macro step needs delay_ms")?,
                        operation: Operation::from_json(&step["operation"])?,
                    });
                }
                profile.macros.push(Macro { name, steps });
            }
        }
        Engine::new(profile)?
    };
    let mut results = Vec::new();
    let mut failure = None;
    let stopped = std::cell::Cell::new(false);
    engine.dispatch(
        &KeyEvent { pressed: input["pressed"].as_bool().unwrap_or(true), stroke },
        &mut |operation| {
            if !stopped.get() {
                match hotkey_macros::ExpandedAction::try_from(operation).and_then(&mut act) {
                    Ok(result) => results.push(result),
                    Err(error) => {
                        stopped.set(true);
                        failure = Some(error);
                    }
                }
            }
        },
        &mut |delay| {
            if !stopped.get() {
                std::thread::sleep(std::time::Duration::from_millis(delay));
            }
        },
    )?;
    failure.map_or(Ok(results), Err)
}
