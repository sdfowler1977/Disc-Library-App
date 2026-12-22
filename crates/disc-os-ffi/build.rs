use std::path::{Path, PathBuf};

fn find_linux_so(name: &str) -> Option<PathBuf> {
    let dirs = [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib/aarch64-linux-gnu",
        "/lib/x86_64-linux-gnu",
        "/lib/aarch64-linux-gnu",
        "/usr/lib64",
        "/usr/lib",
    ];
    for d in dirs {
        let p = Path::new(d).join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

#[cfg(unix)]
fn link_versioned_so(out_dir: &Path, lib_name: &str, so_file: &str, cfg_name: &str) {
    if let Some(target) = find_linux_so(so_file) {
        let link_path = out_dir.join(format!("lib{lib_name}.so"));
        let _ = std::fs::remove_file(&link_path);
        if std::os::unix::fs::symlink(&target, &link_path).is_ok() {
            println!("cargo:rustc-cfg={cfg_name}");
            println!("cargo:rustc-link-lib=dylib={lib_name}");
            println!("cargo:rerun-if-changed={}", target.display());
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(has_pipewire)");
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" {
        #[cfg(unix)]
        if let Ok(out) = std::env::var("OUT_DIR") {
            let out_dir = PathBuf::from(out);
            println!("cargo:rustc-link-search=native={}", out_dir.display());
            link_versioned_so(&out_dir, "pipewire-0.3", "libpipewire-0.3.so.0", "has_pipewire");
        }
    }
}
