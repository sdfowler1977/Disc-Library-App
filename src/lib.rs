//! Disc Library — capture, master, deliver.
//!
//! The product's library target. Every engine, the command line, the served
//! session and the shipped window live here, so the integration tests reach
//! the very modules the product runs instead of a second copy of them.

mod output_audit;
mod restore_presets;
mod upscale_rust;
mod ai_providers;
mod unified_pipeline;
#[allow(dead_code)]
mod audio_mastering;
mod autopilot;
#[allow(dead_code)] mod batch_queue;
mod bridge;
mod capture;
#[allow(dead_code)] mod dazzle_audio_sub_widgets;
#[allow(dead_code)] mod dazzle_capture_widgets;
// The capture engine tree is reached from the product, but several of its
// parts still only run on the platforms that offer the hardware they drive.
#[allow(dead_code)]
mod screen_capture;
mod replay_buffer;
#[allow(dead_code)]
mod dazzle_drive_widgets;
#[allow(dead_code)]
mod dazzle_series_widgets;
mod command;
mod content_match;
// The scope engine and the delivery preset catalog are the product's published
// surface: the command line, the served session and the shipped window all
// drive them, and the integration tests reach them here.
pub mod color_scopes;
pub mod delivery_presets;
#[allow(dead_code)] mod crash_safe_mp4;
#[allow(dead_code)] mod dazzle_queue_widgets;
#[allow(dead_code)] mod dazzle_restore_widgets;
#[allow(dead_code)] mod disc_optical;
mod drive_health;
#[allow(dead_code)] mod legacy_intake;
#[allow(dead_code)] mod drive_watcher;
// The settings resolver and the JSON-RPC transport are the product's
// published surface: the integration tests reach them through the library
// target, so the modules they call resolve against the same code the
// product runs.
pub mod overrides;
mod css;
mod dvd_reader;
#[allow(dead_code)] mod layout_scaling;
mod library;
#[allow(dead_code)]
mod library_catalog;
#[allow(dead_code)] mod mp4_mux;
pub mod image_png;
pub mod scope_report;
pub mod delivery_report;
mod settings_registry;
mod media_pipeline;
mod scene_chapters;
mod scene_qc;
mod smart_crop;
mod series;
mod subtitles_chapters;
mod series_planner;
#[allow(dead_code)] mod sr_engine;
#[allow(dead_code)] mod dazzle_scaling_widgets;
#[allow(dead_code)] mod dazzle_library_widgets;
#[allow(dead_code)] mod dazzle_studio_widgets;
#[allow(dead_code)]
mod delivery_profiles;
#[allow(dead_code)] mod dazzle_codec_widgets;
mod detail;
mod detail_reconstruct;
mod engine_cli;
mod disc;
mod bdmv_reader;
#[allow(dead_code)]
mod disc_identity;
mod file_intake;
#[allow(dead_code)]
mod hevc_av1;
#[allow(dead_code)]
mod hdr_color;
mod hdr_dynamic_meta;
mod hdr_gainmap;
mod hw_encoder_tuning;
mod reliability;
#[cfg(windows)] mod media;
#[cfg(target_os="linux")] #[path="linux_media.rs"] mod media;
#[cfg(windows)] #[path="win_platform.rs"] mod native;
#[cfg(target_os="linux")] #[path="linux_platform.rs"] mod native;
#[allow(dead_code)] mod memory_budget;
#[allow(dead_code)]
mod dazzle_catalog_widgets;
pub mod net;
#[allow(dead_code)]
mod network_delivery;
#[allow(dead_code)] mod npu_scheduler;
#[allow(dead_code)] mod accel_kernels;
mod paint;
pub mod snapshot_png;
mod quality;
mod quality_guard;
mod recipe_history;
mod restoration;
mod vhs_restore;
#[allow(dead_code)] mod vhs_tbc;
#[allow(dead_code)] mod denoise_grain;
mod grain_dither;
#[allow(dead_code)] mod timeline_edl;
#[allow(dead_code)]
mod video_filters;
#[allow(dead_code)]
mod capture_playbooks;
#[allow(dead_code)]
mod transport_srt;
#[allow(dead_code)]
mod multicam_sync;
#[allow(dead_code)]
mod studio_audio_mixer;
#[allow(dead_code)]
mod hotkey_macros;
#[allow(dead_code)]
mod proxy_smartrender;
#[allow(dead_code)]
mod time_remap;
#[allow(dead_code)]
mod keyframe_motion;
#[allow(dead_code)]
mod interchange_atoms;
#[allow(dead_code)]
mod media_organizer;
#[allow(dead_code)]
mod dvd_navigator;
#[allow(dead_code)]
mod scene_transitions;
#[allow(dead_code)]
mod dazzle_studio_mixer_widgets;
#[allow(dead_code)]
mod motion_graphics;
#[allow(dead_code)]
mod audio_restoration;
#[allow(dead_code)]
mod render_queue;
mod playback;
mod overlay_removal;
#[allow(dead_code)] mod dvd_remote;
#[allow(dead_code)] mod dvd_nav;
mod planner;
mod picture_clock;
#[allow(dead_code)] mod design_widgets;
#[allow(dead_code)] mod preview_viewport;
mod dazzle_viewport;
mod queue;
#[allow(dead_code)] mod serve_controls;
mod ui;
pub fn run() {
    #[cfg(target_os="linux")] disc_os_ffi::umask::set_umask(0o077);
    overrides::apply_env_aliases();
    let a: Vec<_> = std::env::args().collect();
    if a.get(1).is_some_and(|s| s == "--serve") {
        let cli_port = a.get(2).and_then(|s| s.parse::<u16>().ok());
        if let Some(p) = cli_port {
            overrides::set_cli_override("serve_port", "--serve", &p.to_string());
        }
        let port = cli_port.or_else(|| overrides::resolve_serve_port(&queue::Config::load().extra).value);
        if let Err(e) = bridge::headless(port.map(u64::from)) {
            eprintln!("{e}");
            std::process::exit(1)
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
    if a.get(1).is_some_and(|s| s == "--legacy-intake") {
        println!("{}", legacy_intake::cli(&a).unwrap_or_default());
        return;
    }
    if a.get(1).is_some_and(|s| s == "--autopilot") {
        println!("{}", autopilot::cli(&a).unwrap_or_default());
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
        ui::run(
            None,
            a.get(2).map(String::as_str),
            a.get(3).map(String::as_str).unwrap_or(""),
        );
    } else if a.len() == 3 && a[1] == "--skip-disc" {
        ui::run(Some(&a[2]), None, "")
    } else if a.len() > 1 && a[1] == "--vhs-restore" {
        match vhs_restore::run(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    } else if a.len() > 1 {
        match command::cli(&a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1)
            }
        }
    } else {
        ui::run(None, None, "")
    }
}
#[cfg(test)]
mod tests;

#[cfg(test)]
mod real_disc_fixture_tests;
#[cfg(test)]
mod remap_fixture_tests;
