//! Caller-facing interfaces used by the desktop, command, and integration surfaces.
extern crate self as disc_library;
pub mod capture_playbooks;
pub mod replay_buffer;
pub mod capture_tray_replay;
pub mod recording_pause;
pub mod transport_srt;
pub mod transport_rist;
pub mod stream;
pub mod hotkey_macros;
pub mod layout_scaling;
pub mod memory_budget;
pub mod parse_budget;
pub mod settings_registry;
pub mod job_notifications;
pub mod spoken_language;
pub mod sdi_config;
pub mod sdi_widgets;
pub mod projector_limits;
pub mod denoise_grain;
pub mod delivery_presets;
pub mod streaming_outputs;
pub mod composition_outputs;
pub mod simulcast_failover;
pub mod stream_health;
pub mod jpeg;
pub mod jpeg2000;
pub mod capture_studio_widgets;
pub mod hdr_replay_widgets;
pub mod monitor_picker;
pub mod scaling_widgets;
pub mod studio_mixer_widgets;
pub mod studio_shell;
pub mod scene_transitions;
pub mod timeline_edl;
pub mod teleprompter_overlay;
pub mod nested_sequences;
pub mod multicam_sync;
pub mod quality_guard;
pub mod generation_loss;
pub mod video_filters;
pub mod faded_color_restoration;
pub mod combing_detection;
pub mod planar_video;
pub mod video_stabilizer;
pub mod lip_sync;
pub mod studio_audio_mixer;
pub mod studio_compositor;
pub mod proxy_smartrender;
pub mod time_remap;
pub mod frame_interpolation;
pub mod keyframe_restoration;
pub mod keyframe_motion;
pub mod interchange_atoms;
pub mod legacy_intake;
pub mod radio_podcast;
pub mod tape_media;
pub mod vhs_restore;
pub mod vhs_tbc;
pub mod live_chapter_markers;
pub mod midi_control;
pub mod midi_file;
pub mod media_organizer;
pub mod media_versions;
pub mod actor_director_search_core;
pub mod library_export;
pub mod library_playlists;
pub mod media_hub;
pub mod cover_art;
pub mod audials_autotag;
pub mod motion_graphics;
pub mod audio_codecs;
pub mod audio_bitcrusher;
pub mod replay_gain;
pub mod audio_restoration;
pub mod audio_declipping;
pub mod audio_dereverberation;
pub mod live_voice_chain;
pub mod audio_waveform_editor;
pub mod spectral_editor_defaults;
pub mod tape_audio;
pub mod audio_track_splitter;
pub mod audio_ducking;
    pub mod audio_stereo_widening;
    pub mod audio_tremolo;
pub mod audio_vibrato;
pub mod radio_recorder;
pub mod radio_song_history;
pub mod broadcast_capture;
pub mod desktop_audio_loopback;
pub mod captions_engine;
pub mod subtitle_search;
pub mod teletext_subtitles;
pub mod chroma_key;
pub mod cd_rip;
pub mod disc_mastering;
pub mod disc_filesystem;
#[path = "content_match.rs"]
pub mod content_match;
pub mod content_fingerprint;
pub mod iso_archive;
pub mod intro_credits_markers;
pub mod hevc_av1;
pub mod music_video_rip;
pub mod hdr_color;
pub mod hdr_metadata;
pub mod color_scopes;
pub mod video_colorization;
pub mod halftone_print;
pub mod privacy_pixelation;
pub mod oil_paint;
pub mod posterize_effect;
pub mod kaleidoscope;
pub mod tilt_shift;
pub mod motion_blur;
pub mod watercolor_effect;
pub mod bloom_effect;
pub mod overrides;
pub mod render_delay_filter;
pub mod source_scroll_filter;
pub mod pgs_subtitles;
pub mod ui_font;
pub mod premiere_ingest;
pub mod playback_loops;
pub mod radiance_hdr;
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
    #[path = "av1.rs"]
    pub mod av1;
    #[path = "av1_cdf.rs"]
    pub mod av1_cdf;
    #[path = "av1_cpu.rs"]
    pub mod av1_cpu;
    #[path = "av1_dsp.rs"]
    pub mod av1_dsp;
    #[path = "av1_tables.rs"]
    pub(crate) mod av1_tables;
    #[path = "av1_comparison_codec.rs"]
    pub mod av1_comparison_codec;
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
    #[path = "vc3_mezzanine.rs"]
    pub mod vc3_mezzanine;
    #[path = "vc3_tables.rs"]
    pub mod vc3_tables;
    #[path = "dnxhr_tables.rs"]
    pub(crate) mod dnxhr_tables;
    #[path = "dv.rs"]
    pub mod dv;
    #[path = "ffv1.rs"]
    pub mod ffv1;
    #[path = "flv1.rs"]
    pub mod flv1;
    #[path = "flv_audio.rs"]
    pub mod flv_audio;
    #[path = "h264.rs"]
    pub mod h264;
    #[path = "h264_cabac.rs"]
    pub mod h264_cabac;
    #[path = "h264_deblock.rs"]
    pub mod h264_deblock;
    #[path = "hardware_decode.rs"]
    pub mod hardware_decode;
    #[path = "hw_decode.rs"]
    pub mod hw_decode;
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
    #[path = "rdd36.rs"]
    pub mod rdd36;
    /// Compatibility alias for legacy callers of the SMPTE RDD 36 codec module.
    pub use rdd36 as prores;
    #[path = "ps.rs"]
    pub mod ps;
    #[path = "quality.rs"]
    pub mod quality;
    #[path = "reframe.rs"]
    pub mod reframe;
    #[path = "scale.rs"]
    pub mod scale;
    #[path = "source.rs"]
    pub mod source;
    #[path = "topology.rs"]
    pub mod topology;
    #[path = "transport.rs"]
    pub mod transport;
    #[path = "types.rs"]
    pub mod types;
    #[path = "video_track.rs"]
    pub mod video_track;
    #[path = "vorbis.rs"]
    pub mod vorbis;
    #[path = "vp8.rs"]
    pub mod vp8;
    #[path = "vc3.rs"]
    pub mod vc3;
    #[path = "vp9.rs"]
    pub mod vp9;

    #[allow(unused_imports)]
    pub use source::{probe, target_size_with_par, SourceKind};
    pub use topology::{active_memory_policy, active_topology};
    pub use types::{MarkerSpan, MediaTags};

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
pub mod watch_folder_convert;
pub mod watch_state;
#[cfg(windows)]
#[path = "win_platform.rs"]
pub mod native;
#[cfg(target_os = "linux")]
#[path = "linux_platform.rs"]
pub mod native;
pub mod snapshot_png;
pub mod paint;
pub mod design_widgets;
pub mod mezzanine_codecs;
pub mod png_encoder;
pub mod preview_av_codecs;
pub mod preview_media_io;
pub mod preview_stills;
pub mod dpx_codec;
pub mod preview_viewport;
pub mod psd;
pub mod tiff;
pub mod pcx;
pub mod bdmv_reader;
pub mod disc_optical;
pub mod dvd_remote;
pub mod stream_ingest;
pub(crate) mod radio_catalog;
#[path = "dvd_nav/title_set.rs"]
pub mod title_set;
pub mod scene_collections;
pub mod web_page;
pub mod text_input;
pub mod copy_repair;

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
    } else if input["profile"].is_object() {
        Engine::new(Profile::from_json(&input["profile"])?)?
    } else if input["bindings"].is_array() {
        let mut document = Profile::default().to_json();
        document["bindings"] = input["bindings"].clone();
        if let Some(macros) = input.get("macros") {
            document["macros"] = macros.clone();
        }
        Engine::new(Profile::from_json(&document)?)?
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
