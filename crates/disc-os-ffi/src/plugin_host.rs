//! Self-contained audio DSP module path validator and declarative recipe loader.
//!
//! All audio processing runs strictly inside the product's own pure-Rust 64-bit
//! floating-point DSP engine. No external executable, shared library, or runtime
//! binary is ever loaded (`LoadLibrary` / `dlopen` are not used). Users may supply
//! local declarative DSP rack recipe files (`.json`) as data; paths are validated
//! strictly (no parent traversal, no symlinks, regular file only, bounded size,
//! and explicit refusal of native executable or shared-library binaries).

use std::path::Path;

/// Maximum declarative DSP module recipe file size (4 MiB).
pub const MAX_MODULE_RECIPE_BYTES: u64 = 4 * 1024 * 1024;

/// Blocked external binary / shared-library file extensions.
const BLOCKED_BINARY_EXTENSIONS: &[&str] = &[
    "dll", "so", "dylib", "exe", "ocx", "sys", "drv", "bin", "bundle", "component",
    "clap", "vst", "vst3", "au", "aax", "aaxplugin",
];

/// Descriptor kind for a validated local audio DSP module recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioModuleFormat {
    /// Declarative pure-Rust DSP rack recipe stored as JSON data.
    DeclarativeRecipe,
}

impl AudioModuleFormat {
    pub const fn key(self) -> &'static str {
        match self {
            Self::DeclarativeRecipe => "declarative_dsp_recipe",
        }
    }
}

/// Validated metadata and text payload read from a local declarative DSP recipe.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedModuleRecipe {
    pub format: AudioModuleFormat,
    pub stem: String,
    pub contents: String,
}

fn has_blocked_binary_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BLOCKED_BINARY_EXTENSIONS.iter().any(|&b| b == lower)
}

fn has_executable_magic(bytes: &[u8]) -> bool {
    if bytes.len() >= 2 && &bytes[..2] == b"MZ" {
        return true;
    }
    if bytes.len() >= 4 {
        let head = &bytes[..4];
        if head == b"\x7fELF"
            || head == [0xFE, 0xED, 0xFA, 0xCE]
            || head == [0xFE, 0xED, 0xFA, 0xCF]
            || head == [0xCE, 0xFA, 0xED, 0xFE]
            || head == [0xCF, 0xFA, 0xED, 0xFE]
            || head == [0xCA, 0xFE, 0xBA, 0xBE]
        {
            return true;
        }
    }
    false
}

/// Validate a user-supplied local DSP module recipe path before reading.
///
/// Enforces:
/// - non-empty path without `..` parent traversal segments
/// - no symlinks; must refer to an existing regular file within the size limit
/// - explicit rejection of external shared-library or executable binaries
pub fn validate_plugin_path(path: &Path) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err("DSP module recipe path must not be empty".into());
    }
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err(format!(
            "DSP module recipe path {} must not contain '..' segments",
            path.display()
        ));
    }
    if has_blocked_binary_extension(path) {
        return Err(format!(
            "Refusing external binary module {}: runtime binary loading is prohibited; supply a declarative JSON DSP recipe or built-in module id",
            path.display()
        ));
    }
    let meta = std::fs::symlink_metadata(path)
        .map_err(|e| format!("DSP module recipe {} is inaccessible: {e}", path.display()))?;
    if meta.file_type().is_symlink() {
        return Err(format!(
            "Refusing symlink DSP module recipe path {}",
            path.display()
        ));
    }
    if !meta.is_file() {
        return Err(format!(
            "DSP module recipe path {} must refer to a regular file",
            path.display()
        ));
    }
    if meta.len() > MAX_MODULE_RECIPE_BYTES {
        return Err(format!(
            "DSP module recipe {} exceeds maximum size ({} > {} bytes)",
            path.display(),
            meta.len(),
            MAX_MODULE_RECIPE_BYTES
        ));
    }
    Ok(())
}

/// Validate and load a local declarative JSON DSP module recipe file.
///
/// Rejects external executables/shared libraries by both extension and file
/// header magic bytes, and verifies valid UTF-8 JSON object text before
/// returning it to the pure-Rust DSP mixer engine.
pub fn load_module_recipe(path: &Path) -> Result<LoadedModuleRecipe, String> {
    validate_plugin_path(path)?;
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Unable to read DSP module recipe {}: {e}", path.display()))?;
    if has_executable_magic(&bytes) {
        return Err(format!(
            "Refusing binary payload {}: runtime binary loading is prohibited",
            path.display()
        ));
    }
    let text = String::from_utf8(bytes).map_err(|_| {
        format!(
            "DSP module recipe {} must be valid UTF-8 JSON text",
            path.display()
        )
    })?;
    let trimmed = text.trim();
    if !trimmed.starts_with('{') || !trimmed.ends_with('}') {
        return Err(format!(
            "DSP module recipe {} must contain a JSON object",
            path.display()
        ));
    }
    let stem = path
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    Ok(LoadedModuleRecipe {
        format: AudioModuleFormat::DeclarativeRecipe,
        stem,
        contents: text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_parent_traversal_and_binary_extensions() {
        assert!(validate_plugin_path(Path::new("../evil.json")).is_err());
        assert!(validate_plugin_path(Path::new("external.dll")).is_err());
        assert!(validate_plugin_path(Path::new("external.so")).is_err());
        assert!(validate_plugin_path(Path::new("external.clap")).is_err());
    }

    #[test]
    fn loads_declarative_json_and_rejects_binary_magic() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("disc-dsp-recipe-{stamp}"));
        std::fs::create_dir_all(&dir).expect("temp dir");

        let recipe = dir.join("warm_bus.json");
        std::fs::write(&recipe, r#"{"name":"Warm Bus","stages":[{"id":"builtin:tape_saturator","params":{"drive":2.5}}]}"#)
            .expect("write recipe");
        let loaded = load_module_recipe(&recipe).expect("valid recipe must load");
        assert_eq!(loaded.format, AudioModuleFormat::DeclarativeRecipe);
        assert_eq!(loaded.stem, "warm_bus");
        assert!(loaded.contents.contains("tape_saturator"));

        let disguised_elf = dir.join("disguised.json");
        std::fs::write(&disguised_elf, b"\x7fELF\x02\x01\x01\x00").expect("write elf");
        assert!(
            load_module_recipe(&disguised_elf).is_err(),
            "ELF magic disguised as .json must be refused"
        );

        let disguised_pe = dir.join("disguised_pe.json");
        std::fs::write(&disguised_pe, b"MZ\x90\x00\x03\x00").expect("write pe");
        assert!(
            load_module_recipe(&disguised_pe).is_err(),
            "PE magic disguised as .json must be refused"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
