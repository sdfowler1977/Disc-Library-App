#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod accelerator;
mod adaptive_stream_export;
mod ai_providers;
mod animated_gif;
mod audio_io;
#[allow(dead_code)]
mod audio_mastering;
mod audio_sub_widgets;
mod auto_reframe;
mod autopilot;
#[allow(dead_code)]
mod batch_queue;
mod beat_analysis;
mod bonus_extras;
mod bridge;
mod caption_burn_in;
mod capture;
mod capture_performance;
mod capture_select;
mod capture_studio_widgets;
#[allow(dead_code)]
mod capture_widgets;
mod comparison;
mod frame_bench;
mod generation_loss_operation;
mod guided;
mod output_audit;
mod restore_presets;
mod speech_boost;
mod unified_pipeline;
mod universal_auto_capture;
mod upscale_rust;
// The capture engine tree is reached from the product, but several of its
// parts still only run on the platforms that offer the hardware they drive.
#[allow(dead_code)]
mod screen_capture;
use disc_library::{capture_tray_replay, replay_buffer};
mod color_scopes;
mod drive_widgets;
mod halftone_print;
mod kaleidoscope;
#[cfg(test)]
#[path = "../tests/support/live_replay.rs"]
mod live_replay;
mod motion_blur;
#[allow(dead_code)]
mod series_widgets;
mod tilt_shift;
mod watercolor_effect;
use disc_library::bloom_effect;
mod audio_fingerprint;
mod audio_phaser;
mod audio_reverb;
mod clip_color_match;
mod command;
mod conversion_resources;
mod loudness_normalizer;
mod motion_tracking_masks;
mod stereo_media;
mod surround_upmix;
mod tremolo_media;
mod vibrato;
pub use disc_library::content_match;
mod container_recording;
mod conversion_profiles;
mod crash_safe_mp4;
#[allow(dead_code)]
mod disc_optical;
mod drive_health;
#[allow(dead_code)]
mod live_voice_widgets;
mod queue_widgets;
mod recording_recovery_prompt;
#[allow(dead_code)]
mod restore_widgets;
use disc_library::{legacy_intake, radio_podcast, tape_media, vhs_restore, vhs_tbc};
mod drive_watcher;
pub use disc_library::mezzanine_codecs;
pub use disc_library::overrides;
#[allow(dead_code)]
mod aacs;
mod css;
mod dvd_reader;
#[allow(dead_code)]
mod dvd_subtitles;
pub use disc_library::pgs_subtitles;
pub use disc_library::ui_font;
mod library;
mod library_catalog;
mod library_search;
mod media_metadata;
mod media_version_grouping;
pub use disc_library::intro_credits_markers;
pub use disc_library::library_export;
pub use disc_library::library_playlists;
pub use disc_library::online_metadata;
mod ad_breaks;
mod codec_widgets;
mod combing_video;
#[allow(dead_code)]
mod delivery_profiles;
mod detail;
mod detail_reconstruct;
mod dlna;
mod engine_cli;
#[allow(dead_code)]
mod frame_repair;
mod game_capture;
mod jpeg2000_widgets;
#[allow(dead_code)]
mod library_widgets;
mod media_pipeline;
mod moved_media;
#[allow(dead_code)]
mod mp4_mux;
mod operation_contract;
mod per_app_audio;
#[cfg(test)]
#[path = "../tests/support/recorded_break.rs"]
mod recorded_break;
mod rolling_shutter;
mod scene_chapters;
mod scene_cut;
mod scene_qc;
mod series;
mod series_planner;
mod silence_splitting;
mod smart_crop;
mod spherical_video;
#[allow(dead_code)]
mod sr_engine;
mod streaming_backend;
mod studio_remote;
#[allow(dead_code)]
mod studio_widgets;
mod subtitle_image_recognition;
mod subtitles_chapters;
#[allow(dead_code)]
mod temporal_vsr;
mod timecode_slate;
#[allow(dead_code)]
mod vsr_engine;
use screen_capture::studio::program_camera;
mod bdmv_reader;
mod disc;
mod disc_identity;
mod file_convert;
mod file_intake;
#[allow(dead_code)]
mod hevc_av1;
#[allow(dead_code)]
use disc_library::hdr_color;
mod hdr_dynamic_meta;
mod hdr_gainmap;
mod hdr_passthrough;
mod hw_encoder_tuning;
mod hw_matrix;
#[cfg(windows)]
mod media;
#[cfg(target_os = "linux")]
#[path = "linux_media.rs"]
mod media;
mod reliability;
use disc_library::{native, paint, snapshot_png};
#[allow(dead_code)]
mod accel_kernels;
mod alpha_channel;
mod audio_visualization;
mod bmp_sequence;
mod captions_operation;
#[allow(dead_code)]
mod catalog_widgets;
mod contact_sheet;
mod dds_bc;
mod dds_sequence;
mod dpx_sequence;
mod edit;
mod farbfeld_sequence;
mod film_log_sequence;
mod footage;
mod frame_interpolation;
mod grain_dither;
mod jpeg_sequence;
mod jpegxl;
mod legacy_footage;
mod midi_control_operation;
mod net;
mod network_delivery;
#[allow(dead_code)]
mod npu_scheduler;
mod output_projector;
mod overlay_removal;
mod pcx_sequence;
mod photo_slideshow;
mod picture;
mod playback;
mod png_sequence;
mod projector_feed;
mod projector_window;
mod psd_sequence;
mod qoi_sequence;
mod quality;
mod radio_subscriptions;
mod recipe_history;
mod render;
mod restoration;
mod sgi_rgb_sequence;
mod sound;
mod spectral_audio_editor;
mod tga_sequence;
mod tiff_sequence;
mod vhs_calibration;
mod video_capture_device;
mod webp;
mod webp_sequence;
use disc_library::dvd_remote;
pub use disc_library::watch_state;
mod dvd_nav;
pub mod dvd_remote_window;
mod picture_clock;
mod planner;
use disc_library::{design_widgets, preview_viewport};
mod queue;
mod queue_device;
mod serve_controls;
mod studio_viewport;
mod watch_folder_convert_live;
use disc_library::jpeg;
use disc_library::{
    audials_autotag, audio_ducking, audio_restoration, audio_track_splitter, broadcast_capture,
    captions_engine, cd_rip, chroma_key, desktop_audio_loopback, disc_mastering, interchange_atoms,
    iso_archive, keyframe_motion, live_chapter_markers, media_hub, media_organizer,
    motion_graphics, music_video_rip, premiere_ingest, proxy_smartrender, radio_recorder,
    render_queue, scene_collections, studio_audio_mixer, tape_audio, time_remap, video_filters,
    video_stabilizer, watch_folder_convert, web_page,
};
use disc_library::{
    capture_playbooks, denoise_grain, dispatch_shortcut, hotkey_macros, layout_scaling,
    radiance_hdr, recording_pause, settings_registry, stream, stream_ingest, transport_rist,
    transport_srt,
};
use disc_library::{
    hdr_replay_widgets, jpeg2000, monitor_picker, multicam_sync, quality_guard, scene_transitions,
    simulcast_failover, stream_health, streaming_outputs, studio_mixer_widgets, studio_shell,
    timeline_edl,
};
use disc_library::{memory_budget, scaling_widgets};
#[cfg(test)]
#[path = "../tests/support/container_input.rs"]
mod container_input;
#[cfg(test)]
#[path = "../tests/support/remote_disc.rs"]
mod remote_disc;
#[path = "../tests/support/teletext.rs"]
mod teletext_recording;
mod ui;
fn main() {
    disc_os_ffi::fs::ensure_system_env();
    #[cfg(target_os = "linux")]
    disc_os_ffi::umask::set_umask(0o077);
    #[cfg(windows)]
    disc_os_ffi::capture_devices::set_dpi_awareness();
    overrides::apply_env_aliases();
    desktop_audio_loopback::hydrate_studio_source_from_dir(&queue::home());
    let mut a: Vec<_> = std::env::args().collect();
    a = match engine_cli::configure_and_strip_memory_budget_cli(&a) {
        Ok(clean) => clean,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    a = match engine_cli::configure_and_strip_streaming_limits_cli(&a) {
        Ok(clean) => clean,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    a = match engine_cli::configure_and_strip_hardware_decode_cli(&a) {
        Ok(clean) => clean,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    a = match engine_cli::configure_and_strip_window_backend_cli(&a) {
        Ok(clean) => clean,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    if a.iter()
        .any(|s| s == "--accel-probe" || s == "--accel-bench" || s == "--accel-decode")
    {
        match command::cli(&a) {
            Ok(result) => println!("{result}"),
            Err(error) => {
                eprintln!("{error}");
                std::process::exit(1);
            }
        }
        return;
    }
    a = match frame_bench::configure_and_strip(&a) {
        Ok(clean) => clean,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    if a.get(1).is_some_and(|s| s == "--studio-remote") {
        if let Err(error) = bridge::studio_remote(&a[2..]) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--serve") {
        let cli_port = a.get(2).and_then(|s| s.parse::<u16>().ok());
        if let Some(p) = cli_port {
            overrides::set_cli_override("serve_port", "--serve", &p.to_string());
        }
        let port =
            cli_port.or_else(|| overrides::resolve_serve_port(&queue::Config::load().extra).value);
        let served = bridge::headless(port.map(u64::from));
        desktop_audio_loopback::shutdown();
        let recordings = per_app_audio::shutdown();
        if let Err(e) = served.and(recordings) {
            eprintln!("{e}");
            std::process::exit(1)
        }
        // The projectors that asked for their layout to be saved keep it
        // when the server stops.
        if output_projector::has_session_activity() {
            output_projector::save_layouts_on_exit();
            output_projector::close_all_native_windows_on_exit();
        }
        dvd_remote_window::close_active_window();
        return;
    }
    if a.get(1).is_some_and(|s| s == "--providers") {
        let path = ai_providers::config_path(&queue::home());
        println!("{}", ai_providers::cli(&a, &path).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--intake") {
        println!("{}", file_intake::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--stream-ingest") {
        match disc_library::stream_ingest::cli(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--radio-record") {
        match disc_library::radio_podcast::cli_radio(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--radio-multi") {
        match disc_library::radio_podcast::cli_radio_multi(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--radio-catalog") {
        // Keep both command forms. The earlier flag-style commands that use the
        // older handler options (--out, --name, --favorites, --min-bitrate) keep
        // that handler; every other request, including flag-style search against
        // the shared catalog store, uses the catalog dispatcher.
        let legacy_flags = ["--out", "--name", "--favorites", "--min-bitrate"];
        let legacy_request = a.iter().skip(2).any(|s| legacy_flags.contains(&s.as_str()));
        let result = if legacy_request {
            disc_library::radio_podcast::cli_radio_catalog(&a)
        } else {
            disc_library::stream_ingest::cli_radio_catalog(&a)
        };
        match result {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--radio-wishlist") {
        match disc_library::radio_podcast::cli_radio_wishlist(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--radio-schedule") {
        match disc_library::radio_podcast::cli_radio_schedule(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--podcast-record") {
        match disc_library::radio_podcast::cli_podcast(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--podcast-subscribe") {
        match disc_library::radio_podcast::cli_podcast_subscribe(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--podcast-sync") {
        match disc_library::radio_podcast::cli_podcast_sync(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--hw-verify") {
        let quick = a.iter().any(|s| s == "--quick");
        match hw_matrix::run_hw_verify(quick) {
            Ok(v) => println!("{}", serde_json::to_string_pretty(&v).unwrap_or_default()),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--vcam-status") {
        let caps = disc_os_ffi::vcam_win::probe_windows_virtual_camera();
        let json = serde_json::json!({
            "mf_virtual_camera_api_present": caps.mf_virtual_camera_api_present,
            "software_camera_supported": caps.software_camera_supported,
            "provider_clsid": disc_os_ffi::vcam_com::VCAM_PROVIDER_CLSID_STR,
            "registered_source_clsid": caps.registered_source_clsid,
            "registered_provider_dll": caps.registered_provider_dll,
            "service_registration": caps.shared_mapping_name == disc_os_ffi::vcam_win::VCAM_SERVICE_MAPPING,
            "shared_mapping_name": caps.shared_mapping_name,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
        return;
    }
    #[cfg(windows)]
    if a.get(1)
        .is_some_and(|s| s == "--vcam-register-machine" || s == "--vcam-unregister-machine")
    {
        let result = if a[1] == "--vcam-register-machine" {
            std::env::current_exe()
                .map_err(|e| e.to_string())
                .and_then(|exe| {
                    disc_os_ffi::vcam_com::register_camera_service(
                        &exe.with_file_name("disc_vcam_source.dll"),
                    )
                })
        } else {
            disc_os_ffi::vcam_com::unregister_camera_service()
        };
        if let Err(e) = result {
            eprintln!("Camera service registration unavailable. {e}");
            std::process::exit(1)
        }
        println!("Camera provider registration updated.");
        return;
    }
    if a.get(1).is_some_and(|s| s == "--vcam-register") {
        let dll_path = a.get(2).map(std::path::PathBuf::from).unwrap_or_else(|| {
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(|d| d.join("disc_vcam_source.dll")))
                .unwrap_or_else(|| std::path::PathBuf::from("disc_vcam_source.dll"))
        });
        match disc_os_ffi::vcam_com::register_vcam_com_server(&dll_path) {
            Ok(()) => println!(
                "Registered {} -> {}",
                disc_os_ffi::vcam_com::VCAM_PROVIDER_CLSID_STR,
                dll_path.display()
            ),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--vcam-unregister") {
        match disc_os_ffi::vcam_com::unregister_vcam_com_server() {
            Ok(()) => println!(
                "Unregistered {}",
                disc_os_ffi::vcam_com::VCAM_PROVIDER_CLSID_STR
            ),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--aacs-status") {
        let st = aacs::keydb_status(a.get(2).map(String::as_str));
        let json = serde_json::json!({
            "ready": st.ready(),
            "primary_path": st.primary_path.map(|p| p.display().to_string()),
            "default_install_path": st.default_install_path.display().to_string(),
            "found_paths": st.found_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>(),
            "total_discs": st.total_discs,
            "unit_key_discs": st.unit_key_discs,
            "vuk_discs": st.vuk_discs,
            "media_key_discs": st.media_key_discs,
            "processing_keys": st.processing_keys,
            "bdplus_tables": st.bdplus_tables,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&json).unwrap_or_default()
        );
        return;
    }
    if a.get(1).is_some_and(|s| s == "--aacs-import") {
        let Some(src) = a.get(2) else {
            eprintln!("Usage: disc-library --aacs-import <path-to-KEYDB.cfg>");
            std::process::exit(1);
        };
        match aacs::import_keydb(std::path::Path::new(src)) {
            Ok(st) => {
                let json = serde_json::json!({
                    "imported": true,
                    "ready": st.ready(),
                    "installed_path": st.default_install_path.display().to_string(),
                    "primary_path": st.primary_path.map(|p| p.display().to_string()),
                    "total_discs": st.total_discs,
                    "unit_key_discs": st.unit_key_discs,
                    "vuk_discs": st.vuk_discs,
                    "media_key_discs": st.media_key_discs,
                    "processing_keys": st.processing_keys,
                    "bdplus_tables": st.bdplus_tables,
                });
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json).unwrap_or_default()
                );
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        return;
    }
    // The tape tools answer both shapes: the positional command line the tool
    // documents, and the JSON object the operations pipeline speaks. The JSON
    // shape falls through to command::cli, which routes it to the operation of
    // the same name, exactly as --dvd-nav does.
    if a.get(1).is_some_and(|s| s == "--legacy-intake")
        && !a
            .iter()
            .skip(2)
            .take(2)
            .any(|s| s.trim_start().starts_with('{'))
    {
        if let Err(error) = engine_cli::sync_memory_budget_settings() {
            eprintln!("{error}");
            std::process::exit(1);
        }
        let defaults =
            engine_cli::operation_input("legacy_intake", "{}", false).unwrap_or_else(|error| {
                eprintln!("{error}");
                std::process::exit(1);
            });
        let text = legacy_intake::positional_survey(&a, &defaults).unwrap_or_default();
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                eprintln!("{err}");
                std::process::exit(1);
            }
            if let Some(files) = v.get("files").and_then(|f| f.as_array()) {
                if !files.is_empty()
                    && files
                        .iter()
                        .all(|f| f.get("error").is_some() || f.get("packet_error").is_some())
                {
                    println!("{text}");
                    std::process::exit(1);
                }
            }
        }
        println!("{text}");
        return;
    }
    if let Some(answer) = autopilot::cli(&a) {
        println!("{answer}");
        if answer.get("error").is_some() {
            eprintln!("{}", answer["error"].as_str().unwrap_or_default());
            std::process::exit(1);
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--scene-qc") {
        println!("{}", scene_qc::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--scene-chapters") {
        println!("{}", scene_chapters::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--series-plan") {
        println!("{}", series_planner::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--smart-crop") {
        println!("{}", smart_crop::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--output-audit") {
        println!("{}", output_audit::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1)
        .is_some_and(|s| s == "--subtitles" || s == "--render" || s == "--chapters" || s == "--cc")
    {
        match subtitles_chapters::cli(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--snapshot") {
        for arg in a.iter().skip(4) {
            if let Some(spec) = arg.strip_prefix("--cli-override=") {
                let mut parts = spec.splitn(3, '=');
                if let (Some(k), Some(f), Some(v)) = (parts.next(), parts.next(), parts.next()) {
                    overrides::set_cli_override(k, f, v);
                }
            }
        }
        if let Err(e) = ui::run(
            None,
            a.get(2).map(String::as_str),
            a.get(3).map(String::as_str).unwrap_or(""),
        ) {
            eprintln!("{e}");
            std::process::exit(1);
        }
    } else if a.len() == 3 && a[1] == "--skip-disc" {
        if let Err(e) = ui::run(Some(&a[2]), None, "") {
            eprintln!("{e}");
            std::process::exit(1);
        }
    } else if a.len() > 1
        && a[1] == "--vhs-restore"
        && !a.get(2).is_some_and(|s| s.trim_start().starts_with('{'))
    {
        match vhs_restore::run(&a[1..]) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    } else if a.len() > 1 && a[1] == "--vhs-calibrate" {
        let answer = match a.get(2) {
            Some(value) if value.trim_start().starts_with('{') => {
                crate::engine_cli::operation_arguments("vhs_calibration", &a[2..]).and_then(
                    |input| {
                        crate::engine_cli::operation("vhs_calibration", &input)
                            .map(|report| report.to_string())
                    },
                )
            }
            _ => vhs_calibration::run(&a[1..]),
        };
        match answer {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    } else if a.len() > 1 {
        let result = command::cli(&a);
        // Only persist/close projector layouts if this CLI process actually
        // opened, restored, or mutated projector sessions; unrelated commands
        // and read-only queries never touch output_projector.json.
        if output_projector::has_session_activity() {
            output_projector::save_layouts_on_exit();
            output_projector::close_all_native_windows_on_exit();
        }
        match result {
            Ok(s) => {
                if !s.is_empty() {
                    println!("{s}");
                }
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    } else {
        if let Err(e) = ui::run(None, None, "") {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod real_disc_fixture_tests;
#[cfg(test)]
mod remap_fixture_tests;
