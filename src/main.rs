#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod comparison;
mod output_audit;
mod accelerator;
mod adaptive_stream_export;
mod animated_gif;
mod frame_bench;
mod restore_presets;
mod upscale_rust;
mod ai_providers;
mod unified_pipeline;
mod guided;
mod audio_io;
mod ircam_audio_import;
mod preview_audio;
mod bitcrusher_media;
mod audio_declipping_media;
#[allow(dead_code)]
mod audio_mastering;
mod auto_reframe;
mod bonus_extras;
mod speech_boost;
mod autopilot;
#[allow(dead_code)] mod batch_queue;
mod beat_analysis;
mod generation_loss_operation;
mod bridge;
mod capture;
mod capture_performance;
mod capture_select;
mod universal_auto_capture;
mod audio_sub_widgets;
#[allow(dead_code)] mod capture_widgets;
mod capture_studio_widgets;
mod caption_burn_in;
mod teleprompter_overlay;
// The capture engine tree is reached from the product, but several of its
// parts still only run on the platforms that offer the hardware they drive.
#[allow(dead_code)]
mod screen_capture;
use disc_library::{capture_tray_replay, replay_buffer};
#[cfg(test)]
#[path = "../tests/support/live_replay.rs"]
mod live_replay;
mod drive_widgets;
#[allow(dead_code)] mod series_widgets;
mod color_scopes;
mod halftone_print;
mod privacy_pixelation;
mod emboss_effect;
mod oil_paint;
mod posterize_effect;
mod kaleidoscope;
mod tilt_shift;
mod motion_blur;
mod watercolor_effect;
use disc_library::bloom_effect;
mod motion_tracking_masks;
mod private_data_redaction;
mod loudness_normalizer;
mod replay_gain_tagging;
mod audio_phaser;
mod audio_reverb;
mod flanger_effect;
mod dereverberation;
mod au_import;
mod stereo_media;
mod tremolo_media;
mod vibrato;
mod surround_upmix;
mod clip_color_match;
mod faded_color_media;
mod audio_fingerprint;
mod command;
mod conversion_resources;
pub use disc_library::content_match;
mod crash_safe_mp4;
mod container_recording;
mod vc3_codec;
mod conversion_profiles;
mod recording_recovery_prompt;
mod queue_widgets;
#[allow(dead_code)] mod restore_widgets;
#[allow(dead_code)] mod live_voice_widgets;
#[allow(dead_code)] mod disc_optical;
mod drive_health;
use disc_library::{legacy_intake, radio_podcast, radio_song_history, tape_media, vhs_restore, vhs_tbc};
mod drive_watcher;
pub use disc_library::mezzanine_codecs;
pub use disc_library::overrides;
mod css;
#[allow(dead_code)] mod aacs;
mod dvd_reader;
#[allow(dead_code)] mod dvd_subtitles;
pub use disc_library::pgs_subtitles;
pub use disc_library::ui_font;
mod library;
mod library_catalog;
mod library_search;
mod actor_director_tag_search;
mod library_tag_naming;
mod media_metadata;
mod media_version_grouping;
mod save_locations;
mod portable_device_transfer;
pub use disc_library::library_export;
pub use disc_library::library_playlists;
pub use disc_library::intro_credits_markers;
mod per_app_audio;
mod game_capture;
#[allow(dead_code)] mod mp4_mux;
mod media_pipeline;
mod moved_media;
mod scene_chapters;
mod ad_breaks;
mod post_save_verification;
#[cfg(test)]
#[path = "../tests/support/recorded_break.rs"]
mod recorded_break;
mod scene_cut;
mod silence_splitting;
mod scene_qc;
mod combing_video;
mod smart_crop;
mod rolling_shutter;
mod spherical_video;
mod series;
mod subtitles_chapters;
mod subtitle_alignment;
mod subtitle_image_recognition;
mod series_planner;
mod timecode_slate;
#[allow(dead_code)] mod sr_engine;
#[allow(dead_code)] mod temporal_vsr;
#[allow(dead_code)] mod vsr_engine;
#[allow(dead_code)] mod frame_repair;
#[allow(dead_code)] mod library_widgets;
#[allow(dead_code)] mod studio_widgets;
#[allow(dead_code)]
mod delivery_profiles;
mod codec_widgets;
mod jpeg2000_widgets;
mod detail;
mod detail_reconstruct;
mod dlna;
mod engine_cli;
mod operation_contract;
mod streaming_backend;
mod studio_remote;
use screen_capture::studio::program_camera;
mod disc;
mod bdmv_reader;
mod disc_identity;
mod file_intake;
mod file_convert;
#[allow(dead_code)]
mod hevc_av1;
#[allow(dead_code)]
use disc_library::hdr_color;
mod hdr_dynamic_meta;
mod hdr_gainmap;
mod hdr_passthrough;
mod hw_encoder_tuning;
mod hw_matrix;
mod reliability;
#[cfg(windows)] mod media;
#[cfg(target_os="linux")] #[path="linux_media.rs"] mod media;
use disc_library::{native, paint, snapshot_png};
#[allow(dead_code)] mod catalog_widgets;
mod net;
mod network_delivery;
mod output_projector;
mod photo_slideshow;
mod processing_extensions;
mod audio_visualization;
mod radio_subscriptions;
mod projector_feed;
mod projector_window;
#[allow(dead_code)] mod npu_scheduler;
#[allow(dead_code)] mod accel_kernels;
mod quality;
mod recipe_history;
mod restoration;
mod video_capture_device;
mod vhs_calibration;
mod grain_dither;
mod footage;
mod legacy_footage;
mod alpha_channel;
mod dpx_sequence;
mod tiff_sequence;
mod film_log_sequence;
mod contact_sheet;
mod webp;
mod webp_sequence;
mod jpeg_sequence;
mod qoi_sequence;
mod bmp_sequence;
mod psd_sequence;
mod farbfeld_sequence;
mod dds_bc;
mod dds_sequence;
mod sgi_rgb_sequence;
mod pcx_sequence;
mod png_sequence;
mod tga_sequence;
mod verified_copy_repair;
use disc_library::copy_repair;
mod jpegxl;
mod captions_operation;
mod midi_control_operation;
mod edit;
mod sound;
mod frame_interpolation;
mod spectral_audio_editor;
mod picture;
mod render;
mod playback;
mod overlay_removal;
use disc_library::dvd_remote;
pub use disc_library::watch_state;
pub mod dvd_remote_window;
mod dvd_nav;
mod planner;
mod picture_clock;
use disc_library::{design_widgets, pcx, playback_loops, preview_media_io, preview_stills, preview_viewport, tiff};
mod studio_viewport;
mod queue;
mod queue_device;
mod serve_controls;
mod watch_folder_convert_live;
use disc_library::{denoise_grain, delivery_presets, capture_playbooks, dispatch_shortcut, hotkey_macros, layout_scaling, recording_pause, radiance_hdr, settings_registry, stream, stream_ingest, transport_rist, transport_srt};
use disc_library::{scaling_widgets, memory_budget};
use disc_library::jpeg;
use disc_library::{simulcast_failover, streaming_outputs, composition_outputs, stream_health, jpeg2000, hdr_replay_widgets, monitor_picker, studio_mixer_widgets, studio_shell, scene_transitions, timeline_edl, multicam_sync, quality_guard};
use disc_library::{video_filters, video_stabilizer, studio_audio_mixer, studio_compositor, proxy_smartrender, time_remap, keyframe_motion, interchange_atoms, live_chapter_markers, media_hub, media_organizer, motion_graphics, audio_restoration, audio_track_splitter, audio_ducking, audials_autotag, radio_recorder, broadcast_capture, music_video_rip, desktop_audio_loopback, cd_rip, chroma_key, disc_mastering, iso_archive, render_queue, scene_collections, captions_engine, tape_audio, premiere_ingest, watch_folder_convert, web_page};
mod ui;
#[cfg(test)]
#[path = "../tests/support/remote_disc.rs"]
mod remote_disc;
#[cfg(test)]
#[path = "../tests/support/container_input.rs"]
mod container_input;
#[cfg(test)]
#[path = "../tests/support/teletext.rs"]
mod teletext_recording;
fn main() {
    disc_os_ffi::fs::ensure_system_env();
    #[cfg(target_os="linux")] disc_os_ffi::umask::set_umask(0o077);
    #[cfg(windows)] disc_os_ffi::capture_devices::set_dpi_awareness();
    overrides::apply_env_aliases();
    desktop_audio_loopback::hydrate_studio_source_from_dir(&queue::home());
    let mut a: Vec<_> = std::env::args().collect();
    a = match engine_cli::configure_and_strip_memory_budget_cli(&a) {
        Ok(clean) => clean,
        Err(error) => { eprintln!("{error}"); std::process::exit(1); }
    };
    a = match engine_cli::configure_and_strip_streaming_limits_cli(&a) {
        Ok(clean) => clean,
        Err(error) => { eprintln!("{error}"); std::process::exit(1); }
    };
    a = match engine_cli::configure_and_strip_hardware_decode_cli(&a) {
        Ok(clean) => clean,
        Err(error) => { eprintln!("{error}"); std::process::exit(1); }
    };
    a = match engine_cli::configure_and_strip_window_backend_cli(&a) {
        Ok(clean) => clean,
        Err(error) => { eprintln!("{error}"); std::process::exit(1); }
    };
    if a.get(1).is_some_and(|s| s == processing_extensions::worker::WORKER_FLAG) {
        // One extension runs in this process so a faulty extension cannot
        // take recording or preview down with it.
        std::process::exit(processing_extensions::worker::run_worker());
    }
    if a.iter().any(|s| s == "--accel-probe" || s == "--accel-bench" || s == "--accel-decode") {
        match command::cli(&a) {
            Ok(result) => println!("{result}"),
            Err(error) => { eprintln!("{error}"); std::process::exit(1); }
        }
        return;
    }
    a = match frame_bench::configure_and_strip(&a) {
        Ok(clean) => clean,
        Err(error) => { eprintln!("{error}"); std::process::exit(1); }
    };
    if a.get(1).is_some_and(|s| s == "--studio-remote") {
        let code = if let Err(error) = bridge::studio_remote(&a[2..]) {
            eprintln!("{error}");
            1
        } else {
            0
        };
        disc_os_ffi::compute::finish_process_exit_if_npu_detached(code);
        if code != 0 {
            std::process::exit(code);
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--serve") {
        let cli_port = a.get(2).and_then(|s| s.parse::<u16>().ok());
        if let Some(p) = cli_port {
            overrides::set_cli_override("serve_port", "--serve", &p.to_string());
        }
        let port = cli_port.or_else(|| overrides::resolve_serve_port(&queue::Config::load().extra).value);
        let served = bridge::headless(port.map(u64::from));
        desktop_audio_loopback::shutdown();
        let recordings = per_app_audio::shutdown();
        // The projectors that asked for their layout to be saved keep it
        // when the server stops.
        if output_projector::has_session_activity() {
            output_projector::save_layouts_on_exit();
            output_projector::close_all_native_windows_on_exit();
        }
        dvd_remote_window::close_active_window();
        let code = if let Err(e) = served.and(recordings) {
            eprintln!("{e}");
            1
        } else {
            0
        };
        disc_os_ffi::compute::finish_process_exit_if_npu_detached(code);
        if code != 0 {
            std::process::exit(code);
        }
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
        let legacy_request = a
            .iter()
            .skip(2)
            .any(|s| legacy_flags.contains(&s.as_str()));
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
        println!("{}", serde_json::to_string_pretty(&json).unwrap_or_default());
        return;
    }
    #[cfg(windows)]
    if a.get(1).is_some_and(|s| s == "--vcam-register-machine" || s == "--vcam-unregister-machine") {
        let result = if a[1] == "--vcam-register-machine" {
            std::env::current_exe().map_err(|e| e.to_string()).and_then(|exe| {
                disc_os_ffi::vcam_com::register_camera_service(&exe.with_file_name("disc_vcam_source.dll"))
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
        let dll_path = a
            .get(2)
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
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
        println!("{}", serde_json::to_string_pretty(&json).unwrap_or_default());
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
                println!("{}", serde_json::to_string_pretty(&json).unwrap_or_default());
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
        && !a.iter().skip(2).take(2).any(|s| s.trim_start().starts_with('{'))
    {
        if let Err(error) = engine_cli::sync_memory_budget_settings() {
            eprintln!("{error}");
            std::process::exit(1);
        }
        let defaults = engine_cli::operation_input("legacy_intake", "{}", false)
            .unwrap_or_else(|error| {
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
    if a.get(1).is_some_and(|s| s == "--subtitles" || s == "--render" || s == "--chapters" || s == "--cc") {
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
