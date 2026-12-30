use std::{fs, path::PathBuf};
fn main() {
    let root = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let dir = root.join("design");
    println!("cargo:rerun-if-changed=design");
    if std::env::var("TARGET").unwrap().ends_with("windows-msvc") {
        println!("cargo:rustc-link-arg={}", dir.join("movie.res").display());
        // The CLI dispatch and nested streaming configuration frames exceed
        // the default 1 MiB main stack in unoptimized builds. Reserve address
        // space for the main thread only. Pages are committed on demand.
        println!("cargo:rustc-link-arg-bin=disc-library=/STACK:8388608");
        // Without an execution level, Windows can misidentify test names
        // such as media_dispatch as installers and refuse an ordinary run.
        println!("cargo:rustc-link-arg-tests=/MANIFEST:EMBED");
        println!("cargo:rustc-link-arg-tests=/MANIFESTUAC:level='asInvoker'");
    }
    // Compile UI slot names and labels into the native renderer. The rest
    // of each design file is editable layout and accessibility metadata.
    let mut code = String::new();
    for page in ["import", "review", "connections", "preview", "settings", "operations", "studio", "restore"] {
        let def =
            fs::read_to_string(dir.join(format!("pages/page.disc-library.{page}.dzv3"))).unwrap();
        let line = def
            .lines()
            .find(|l| l.trim().starts_with("\"surface_identity\":"))
            .unwrap();
        let id = line.split_once(':').unwrap().1.trim().trim_end_matches(',');
        code.push_str(&format!(
            "pub const PAGE_{}:&str={id};\n",
            page.to_uppercase()
        ));
    }
    let spec = fs::read_to_string(dir.join("ui.json")).unwrap();
    for name in [
        "Read disc",
        "Add video",
        "Disc folder",
        "Movie folder",
        "Resolution",
        "Auto-start on insert",
        "Eject after reading",
        "Connections",
        "Export",
        "Apply",
    ] {
        let k = name.to_uppercase().replace([' ', '-'], "_");
        let text = spec
            .split("\"name\":\"")
            .filter_map(|s| s.split('"').next())
            .find(|&s| s == name)
            .unwrap();
        code.push_str(&format!("pub const {k}:&str={text:?};\n"))
    }
    fs::write(
        PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("design.rs"),
        code,
    )
    .unwrap();

    // The optional product-owned module runs on the DSP, independent of
    // the Windows host CPU. Discovery still requires a matching driver.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let source = root.join("crates/disc-os-ffi/dsp/disc_signal.so");
        let catalog = root.join("crates/disc-os-ffi/dsp/libdisc_signal.cat");
        println!("cargo:rerun-if-changed={}", source.display());
        println!("cargo:rerun-if-changed={}", catalog.display());
        if source.is_file() && catalog.is_file() {
            let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
            let profile = out
                .ancestors()
                .find(|p| p.file_name().is_some_and(|n| n == "build"))
                .and_then(|p| p.parent())
                .unwrap_or_else(|| out.ancestors().nth(3).expect("Cargo output profile"));
            fs::copy(&source, profile.join("libdisc_signal.so"))
                .expect("copy DSP kernel beside Windows executable");
            fs::copy(&catalog, profile.join("libdisc_signal.cat"))
                .expect("copy DSP catalog beside Windows executable");
            let deps = profile.join("deps");
            if deps.is_dir() {
                fs::copy(&source, deps.join("libdisc_signal.so"))
                    .expect("copy DSP kernel beside Windows dependencies");
                fs::copy(&catalog, deps.join("libdisc_signal.cat"))
                    .expect("copy DSP catalog beside Windows dependencies");
            }
        }
    }
}
