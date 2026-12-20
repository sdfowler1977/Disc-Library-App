#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod output_audit;
mod accelerator;
mod frame_bench;
mod restore_presets;
mod upscale_rust;
mod ai_providers;
mod unified_pipeline;
mod audio_mastering;
mod autopilot;
mod batch_queue;
mod bridge;
mod capture;
mod dazzle_audio_sub_widgets;
mod dazzle_capture_widgets;
// The capture engine tree is reached from the product, but several of its
// parts still only run on the platforms that offer the hardware they drive.

mod screen_capture;
mod replay_buffer;
mod dazzle_drive_widgets;
mod dazzle_series_widgets;
mod command;
mod content_match;
mod crash_safe_mp4;
mod dazzle_queue_widgets;
mod dazzle_restore_widgets;
mod disc_optical;
mod drive_health;
mod legacy_intake;
mod drive_watcher;
mod overrides;
mod css;
mod dvd_reader;
mod layout_scaling;
mod library;
mod library_catalog;
mod mp4_mux;
mod media_pipeline;
mod scene_chapters;
mod scene_qc;
mod smart_crop;
mod series;
mod subtitles_chapters;
mod series_planner;
mod sr_engine;
mod dazzle_scaling_widgets;
mod dazzle_library_widgets;
mod dazzle_studio_widgets;
mod delivery_profiles;
mod dazzle_codec_widgets;
mod detail;
mod detail_reconstruct;
mod engine_cli;
mod disc;
mod bdmv_reader;
mod disc_identity;
mod file_intake;
mod hevc_av1;
mod hdr_color;
mod hdr_dynamic_meta;
mod hdr_gainmap;
mod hw_encoder_tuning;
mod reliability;
#[cfg(windows)] mod media;
#[cfg(target_os="linux")] #[path="linux_media.rs"] mod media;
#[cfg(windows)] #[path="win_platform.rs"] mod native;
#[cfg(target_os="linux")] #[path="linux_platform.rs"] mod native;
mod memory_budget;
mod dazzle_catalog_widgets;
mod net;
mod network_delivery;
mod npu_scheduler;
mod accel_kernels;
mod paint;
mod snapshot_png;
mod quality;
mod quality_guard;
mod recipe_history;
mod restoration;
mod vhs_restore;
mod vhs_tbc;
mod denoise_grain;
mod grain_dither;
mod timeline_edl;
mod video_filters;
mod capture_playbooks;
mod transport_srt;
mod multicam_sync;
mod studio_audio_mixer;
mod hotkey_macros;
mod proxy_smartrender;
mod time_remap;
mod keyframe_motion;
mod interchange_atoms;
mod media_organizer;
mod dvd_navigator;
mod scene_transitions;
mod dazzle_studio_mixer_widgets;
mod motion_graphics;
mod audio_restoration;
mod render_queue;
mod playback;
mod overlay_removal;
mod dvd_remote;
mod dvd_nav;
mod planner;
mod picture_clock;
mod design_widgets;
mod preview_viewport;
mod dazzle_viewport;
mod queue;
mod serve_controls;
mod ui;
fn main() {
    #[cfg(target_os="linux")] disc_os_ffi::umask::set_umask(0o077);
    overrides::apply_env_aliases();
    let mut a: Vec<_> = std::env::args().collect();
    if a.iter().any(|s| s == "--accel-probe" || s == "--accel-bench") {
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
