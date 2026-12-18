#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod bridge;
#[path="../crates/disc-os-ffi/src/capture.rs"] mod capture;
mod command;
#[allow(dead_code)] mod disc_optical;
mod dvd_reader;
#[path="../crates/disc-os-ffi/src/library.rs"] mod library;
#[allow(dead_code)] mod mp4_mux;
mod series;
#[allow(dead_code)] mod sr_engine;
#[cfg(any(windows,test))]mod detail;
#[path="../crates/disc-os-ffi/src/disc.rs"] mod disc;
mod reliability;
#[cfg(windows)] #[path="../crates/disc-os-ffi/src/media.rs"] mod media;
#[cfg(target_os="linux")] #[path="../crates/disc-os-ffi/src/linux_media.rs"] mod media;
#[cfg(windows)] #[path="../crates/disc-os-ffi/src/win_platform.rs"] mod native;
#[cfg(target_os="linux")] #[path="../crates/disc-os-ffi/src/linux_platform.rs"] mod native;
mod net;
mod paint;
mod quality;
mod restoration;
#[path="../crates/disc-os-ffi/src/playback.rs"] mod playback;
#[allow(dead_code)] #[path="../crates/disc-os-ffi/src/dvd_remote.rs"] mod dvd_remote;
mod planner;
#[path="../crates/disc-os-ffi/src/queue.rs"] mod queue;
mod ui;
fn main() {
    #[cfg(target_os="linux")] include!("../crates/disc-os-ffi/src/umask.rs");
    let a: Vec<_> = std::env::args().collect();
    if a.get(1).is_some_and(|s| s == "--serve") {
        if let Err(e) = bridge::headless(a.get(2).and_then(|s| s.parse().ok())) {
            eprintln!("{e}");
            std::process::exit(1)
        }
        return;
    }
    if a.get(1).is_some_and(|s| s == "--snapshot") {
        ui::run(
            None,
            a.get(2).map(String::as_str),
            a.get(3).map(String::as_str).unwrap_or(""),
        );
    } else if a.len() == 3 && a[1] == "--skip-disc" {
        ui::run(Some(&a[2]), None, "")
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
