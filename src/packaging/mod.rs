//! The product's own package formats: the writers and readers for the
//! containers the product ships (`.deb`, `.rpm`, `.qpkg`, AppImage, the
//! squashfs filesystem they carry, the tar and ar archives and the gzip
//! deflate stream they are built from) and the Authenticode signature that
//! lets Windows register the camera without a prompt. Every format is written
//! and read by this crate's own code, so building and inspecting a package
//! spawns no external tool.

pub mod appimage;
pub mod archive;
pub mod authenticode;
pub mod bigint;
pub mod deb;
pub mod der;
pub mod deflate;
pub mod digest;
pub mod qpkg;
pub mod rpm;
pub mod squashfs;
pub mod tar;

use serde_json::{json, Value};
use std::fs;
use std::path::Path;

/// The result type every packaging operation returns: a value on success, or
/// a plain human-readable error on failure.
pub type R<T> = Result<T, String>;

/// One file a package carries: a path, the mode bits it should be installed
/// with, its bytes, or the target it links to when `linkto` is set.
#[derive(Clone, Debug)]
pub struct PackageFile {
    pub path: String,
    pub mode: u32,
    pub content: Vec<u8>,
    pub linkto: Option<String>,
}

/// The identity and content of a package: the fields every container format
/// (`.deb` control, RPM header, QPKG manifest, AppImage) carries in its own
/// vocabulary, from which each writer renders its native form.
#[derive(Clone, Debug)]
pub struct Package {
    pub name: String,
    pub version: String,
    pub release: String,
    pub summary: String,
    pub description: String,
    pub license: String,
    pub arch: String,
    pub os: String,
    pub maintainer: String,
    pub files: Vec<PackageFile>,
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// Every field the packaging operation understands, whether it arrives as a
/// saved default or as part of a request.
const PACKAGE_FIELDS: [&str; 14] = [
    "action",
    "format",
    "output",
    "source",
    "name",
    "version",
    "release",
    "summary",
    "description",
    "license",
    "arch",
    "os",
    "maintainer",
    "files",
];

/// The actions the packaging operation dispatches on.
const ACTIONS: [&str; 3] = ["build", "inspect", "sign"];

/// The container formats the builder writes and the inspector reads.
const FORMATS: [&str; 4] = ["deb", "rpm", "qpkg", "appimage"];

/// The architectures a package may name.
const ARCHES: [&str; 4] = ["x86_64", "aarch64", "arm64", "noarch"];

/// Validate a packaging document: every key is one the operation understands,
/// the action, format and architecture are recognised, and the files list is
/// an array of well-formed file objects. Every field is optional, so an empty
/// saved default validates and a request is checked field by field by the
/// action that reads it.
pub fn validate_defaults(x: &Value) -> R<()> {
    let obj = x.as_object().ok_or("The packaging document must be an object")?;
    for key in obj.keys() {
        if !PACKAGE_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown packaging field {key:?}"));
        }
    }
    if let Some(action) = obj.get("action") {
        match action.as_str() {
            Some(value) if ACTIONS.contains(&value) => {}
            Some(other) => return Err(format!("Unknown packaging action {other}")),
            None => return Err("The packaging action must be text".into()),
        }
    }
    if let Some(format) = obj.get("format") {
        match format.as_str() {
            Some(value) if FORMATS.contains(&value) => {}
            Some(other) => return Err(format!("Unknown package format {other}")),
            None => return Err("The package format must be text".into()),
        }
    }
    if let Some(arch) = obj.get("arch") {
        match arch.as_str() {
            Some(value) if ARCHES.contains(&value) => {}
            Some(other) => return Err(format!("Unknown package architecture {other}")),
            None => return Err("The package architecture must be text".into()),
        }
    }
    if let Some(files) = obj.get("files") {
        let list = files.as_array().ok_or("The packaging files must be a list")?;
        for (index, file) in list.iter().enumerate() {
            let entry = file
                .as_object()
                .ok_or_else(|| format!("Packaging file {index} is not an object"))?;
            for key in entry.keys() {
                if !matches!(key.as_str(), "path" | "mode" | "content" | "linkto") {
                    return Err(format!("Unknown packaging file field {key:?}"));
                }
            }
            let path = entry.get("path").and_then(Value::as_str).unwrap_or("");
            if path.is_empty() {
                return Err(format!("Packaging file {index} carries no path"));
            }
        }
    }
    Ok(())
}

/// Read a required non-empty string field from a request.
fn require_str(x: &Value, key: &str) -> R<String> {
    x.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("The packaging request carries no {key}"))
}

/// Read an optional string field, falling back to a default when it is absent
/// or empty.
fn opt_str(x: &Value, key: &str, default: &str) -> String {
    x.get(key)
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| default.to_owned())
}

/// Parse a file mode: a JSON number is used as-is, and text is read as octal
/// (the way permissions are written), with an optional `0o` prefix. An absent
/// or empty mode is the default `0o644`.
fn parse_mode(value: Option<&Value>) -> R<u32> {
    let text = match value {
        None => return Ok(0o644),
        Some(Value::Number(number)) => {
            return number
                .as_u64()
                .map(|mode| mode as u32)
                .ok_or_else(|| "The file mode is too large".to_owned())
        }
        Some(Value::String(text)) => text.trim().to_owned(),
        Some(other) => {
            return Err(format!("The file mode must be text or a number, not {other}"))
        }
    };
    if text.is_empty() {
        return Ok(0o644);
    }
    let digits = text.strip_prefix("0o").unwrap_or(&text);
    u32::from_str_radix(digits, 8).map_err(|_| format!("The file mode {text:?} is not octal"))
}

/// Read the files list of a request into package files.
fn files_from(x: &Value) -> R<Vec<PackageFile>> {
    let list = match x.get("files") {
        None => return Ok(Vec::new()),
        Some(Value::Array(list)) => list,
        Some(other) => return Err(format!("The packaging files must be a list, not {other}")),
    };
    let mut files = Vec::with_capacity(list.len());
    for (index, file) in list.iter().enumerate() {
        let entry = file
            .as_object()
            .ok_or_else(|| format!("Packaging file {index} is not an object"))?;
        let path = entry
            .get("path")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| format!("Packaging file {index} carries no path"))?;
        let mode = parse_mode(entry.get("mode"))?;
        let linkto = entry
            .get("linkto")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);
        let content = match entry.get("content") {
            None => Vec::new(),
            Some(Value::String(text)) => text.as_bytes().to_vec(),
            Some(other) => {
                return Err(format!("Packaging file {index} content must be text, not {other}"))
            }
        };
        files.push(PackageFile {
            path: path.to_owned(),
            mode,
            content,
            linkto,
        });
    }
    Ok(files)
}

/// Build the package identity and content a request describes.
fn package_from(x: &Value) -> R<Package> {
    let name = require_str(x, "name")?;
    let version = require_str(x, "version")?;
    let summary = opt_str(x, "summary", &name);
    Ok(Package {
        name,
        version,
        release: opt_str(x, "release", "1"),
        summary,
        description: opt_str(x, "description", ""),
        license: opt_str(x, "license", "Proprietary"),
        arch: opt_str(x, "arch", "x86_64"),
        os: opt_str(x, "os", "linux"),
        maintainer: opt_str(x, "maintainer", "unknown"),
        files: files_from(x)?,
    })
}

/// Identify a package container from its leading bytes: the ar magic of a
/// `.deb`, the RPM lead, the AppImage ELF header, or a gzip stream whose tar
/// tree carries a `qpkg.cfg`.
fn detect_format(data: &[u8]) -> R<String> {
    if data.starts_with(b"!<arch>\n") {
        return Ok("deb".into());
    }
    if data.starts_with(&[0xED, 0xAB, 0xEE, 0xDB]) {
        return Ok("rpm".into());
    }
    if data.len() >= 11 && data.starts_with(b"\x7fELF") && data[8..11] == *b"AI\x02" {
        return Ok("appimage".into());
    }
    if data.starts_with(&[0x1F, 0x8B]) {
        let tree = deflate::gunzip(data)?;
        let entries = tar::parse(&tree)?;
        if entries.iter().any(|entry| entry.name == "qpkg.cfg") {
            return Ok("qpkg".into());
        }
        return Err("The gzip stream is not a QPKG tree: it carries no qpkg.cfg".into());
    }
    Err("The source is not a recognised package container".into())
}

/// Write a container to its output path, creating the parent directory.
fn write_output(path: &str, bytes: &[u8]) -> R<()> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    fs::write(path, bytes).map_err(|error| format!("Cannot write {path}: {error}"))
}

/// Build a container from the request and write it to the output path.
fn build_package(x: &Value) -> R<Value> {
    let format = require_str(x, "format")?;
    let output = require_str(x, "output")?;
    let package = package_from(x)?;
    let bytes = match format.as_str() {
        "deb" => deb::build(&package)?,
        "rpm" => rpm::build(&package)?,
        "qpkg" => qpkg::build(&package)?,
        "appimage" => appimage::build(&package)?,
        other => return Err(format!("Unknown package format {other}")),
    };
    write_output(&output, &bytes)?;
    Ok(json!({
        "action": "build",
        "format": format,
        "path": output,
        "bytes": bytes.len(),
        "sha256": digest::hex(&digest::sha256(&bytes)),
        "files": package.files.len(),
    }))
}

/// Normalise one inspected file to the shape the report carries.
fn listed_file(path: String, mode: u32, size: u64, symlink: bool) -> Value {
    json!({"path": path, "mode": mode, "size": size, "symlink": symlink})
}

/// Read a container, identify its format, and report its identity and files.
fn inspect_package(x: &Value) -> R<Value> {
    let source = require_str(x, "source")?;
    let data = fs::read(&source).map_err(|error| format!("Cannot read {source}: {error}"))?;
    let format = match x.get("format").and_then(Value::as_str) {
        Some(value) if !value.is_empty() => value.to_owned(),
        _ => detect_format(&data)?,
    };
    let (name, version, files) = match format.as_str() {
        "deb" => {
            let parsed = deb::parse(&data)?;
            let files: Vec<Value> = parsed
                .files
                .iter()
                .map(|file| listed_file(file.path.clone(), file.mode, file.size, file.symlink))
                .collect();
            (parsed.name, parsed.version, files)
        }
        "rpm" => {
            let parsed = rpm::parse(&data)?;
            let version = format!("{}-{}", parsed.version, parsed.release);
            let files: Vec<Value> = parsed
                .files
                .iter()
                .map(|file| {
                    listed_file(
                        file.path.clone(),
                        file.mode,
                        file.size.max(0) as u64,
                        !file.linkto.is_empty(),
                    )
                })
                .collect();
            (parsed.name, version, files)
        }
        "qpkg" => {
            let parsed = qpkg::parse(&data)?;
            let field = |key: &str| {
                parsed
                    .manifest
                    .iter()
                    .find(|(name, _)| name == key)
                    .map(|(_, value)| value.clone())
                    .unwrap_or_default()
            };
            let files: Vec<Value> = parsed
                .files
                .iter()
                .map(|file| listed_file(file.path.clone(), file.mode, file.size, file.symlink))
                .collect();
            (field("QPKG_NAME"), field("QPKG_VER"), files)
        }
        "appimage" => {
            let parsed = appimage::parse(&data)?;
            let files: Vec<Value> = parsed
                .files
                .iter()
                .map(|file| listed_file(file.path.clone(), file.mode, file.size, file.symlink))
                .collect();
            (String::new(), String::new(), files)
        }
        other => return Err(format!("Unknown package format {other}")),
    };
    Ok(json!({
        "action": "inspect",
        "format": format,
        "path": source,
        "name": name,
        "version": version,
        "files": files,
    }))
}

/// Sign a PE image with the product's Authenticode signer and verify the
/// result, so Windows 11 registers the camera without a prompt.
fn sign_pe(x: &Value) -> R<Value> {
    let source = require_str(x, "source")?;
    let output = require_str(x, "output")?;
    let data = fs::read(&source).map_err(|error| format!("Cannot read {source}: {error}"))?;
    let signed = authenticode::sign_file(&data, &authenticode::utctime_now())?;
    let verification = authenticode::verify_file(&signed)?;
    write_output(&output, &signed)?;
    Ok(json!({
        "action": "sign",
        "path": output,
        "bytes": signed.len(),
        "sha256": digest::hex(&digest::sha256(&signed)),
        "subject": verification.subject,
        "signing_time": verification.signing_time,
        "serial": verification.serial,
        "verified": true,
    }))
}

/// Run the packaging operation: build a container, inspect one, or sign a PE
/// image, dispatched on the request's `action`.
pub fn operation(x: &Value) -> R<Value> {
    validate_defaults(x)?;
    match require_str(x, "action")?.as_str() {
        "build" => build_package(x),
        "inspect" => inspect_package(x),
        "sign" => sign_pe(x),
        other => Err(format!("Unknown packaging action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A unique scratch directory for one test, cleared of any earlier run.
    fn scratch(name: &str) -> std::path::PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "disc-packaging-{name}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory is created");
        dir
    }

    /// A request that builds a small package with one file and one symlink.
    fn build_request(dir: &std::path::Path, format: &str) -> Value {
        json!({
            "action": "build",
            "format": format,
            "output": dir.join(format!("package.{format}")).to_string_lossy(),
            "name": "disc-library",
            "version": "0.4.41",
            "release": "1",
            "summary": "Optical disc engine",
            "license": "Proprietary",
            "arch": "x86_64",
            "maintainer": "Shawn Fowler <sdfowler1977@gmail.com>",
            "files": [
                {"path": "/usr/bin/disc-library", "mode": "755", "content": "binary"},
                {"path": "/usr/bin/disc-node", "mode": "777", "linkto": "disc-library"},
            ],
        })
    }

    #[test]
    fn every_container_format_round_trips_through_build_and_inspect() {
        for format in FORMATS {
            let dir = scratch(&format!("roundtrip-{format}"));
            let output = dir.join(format!("package.{format}"));
            let request = build_request(&dir, format);
            let built = operation(&request).expect("the package builds");
            assert_eq!(built["action"], "build");
            assert_eq!(built["format"], format);
            assert_eq!(built["files"], 2);
            assert!(output.exists(), "the {format} was written");
            assert_eq!(
                built["bytes"].as_u64(),
                Some(fs::metadata(&output).unwrap().len()),
                "the receipt reports the written size"
            );

            let inspected = operation(&json!({
                "action": "inspect",
                "source": output.to_string_lossy(),
            }))
            .expect("the package inspects");
            assert_eq!(inspected["action"], "inspect");
            assert_eq!(inspected["format"], format);
            let files = inspected["files"].as_array().expect("the file list");
            assert_eq!(files.len(), 2, "the {format} carries both files");
            assert!(
                files.iter().any(|file| file["symlink"] == true),
                "the {format} reports the symlink"
            );
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_built_deb_carries_its_identity_back() {
        let dir = scratch("deb-identity");
        let request = build_request(&dir, "deb");
        operation(&request).expect("the deb builds");
        let output = dir.join("package.deb");
        let inspected = operation(&json!({
            "action": "inspect",
            "source": output.to_string_lossy(),
        }))
        .expect("the deb inspects");
        assert_eq!(inspected["name"], "disc-library");
        assert_eq!(inspected["version"], "0.4.41-1");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_qpkg_inspect_reports_its_manifest_identity() {
        let dir = scratch("qpkg-identity");
        let request = build_request(&dir, "qpkg");
        operation(&request).expect("the qpkg builds");
        let output = dir.join("package.qpkg");
        let inspected = operation(&json!({
            "action": "inspect",
            "source": output.to_string_lossy(),
        }))
        .expect("the qpkg inspects");
        assert_eq!(inspected["name"], "disc-library");
        assert_eq!(inspected["version"], "0.4.41");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_sign_operation_signs_and_verifies_a_pe_image() {
        let dir = scratch("sign");
        let source = dir.join("disc-library.exe");
        fs::write(&source, synthetic_pe()).expect("the PE is written");
        let output = dir.join("disc-library-signed.exe");
        let signed = operation(&json!({
            "action": "sign",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }))
        .expect("the image signs");
        assert_eq!(signed["action"], "sign");
        assert_eq!(signed["verified"], true);
        assert!(output.exists(), "the signed image was written");
        assert!(
            signed["sha256"].as_str().is_some_and(|hash| hash.len() == 64),
            "the receipt carries a sha256"
        );
        assert!(
            signed["signing_time"].as_str().is_some_and(|time| !time.is_empty()),
            "the receipt carries the signing time"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_defaults_rejects_unknown_fields_and_bad_values() {
        let error = validate_defaults(&json!({"frobnicate": true})).expect_err("unknown field");
        assert!(error.contains("frobnicate"), "{error}");
        let error = validate_defaults(&json!({"action": "render"})).expect_err("bad action");
        assert!(error.contains("render"), "{error}");
        let error = validate_defaults(&json!({"format": "zip"})).expect_err("bad format");
        assert!(error.contains("zip"), "{error}");
        let error = validate_defaults(&json!({"arch": "riscv"})).expect_err("bad arch");
        assert!(error.contains("riscv"), "{error}");
        let error =
            validate_defaults(&json!({"files": [{"mode": "755"}]})).expect_err("pathless file");
        assert!(error.contains("path"), "{error}");
        validate_defaults(&json!({})).expect("the empty default validates");
        validate_defaults(&json!({"format": "deb", "arch": "noarch"}))
            .expect("the saved subset validates");
    }

    #[test]
    fn the_operation_requires_its_action_and_fields() {
        let error = operation(&json!({"format": "deb"})).expect_err("the missing action");
        assert!(error.contains("action"), "{error}");
        let dir = scratch("missing-fields");
        let error = operation(&json!({"action": "build", "format": "deb"})).expect_err("no output");
        assert!(error.contains("output"), "{error}");
        let error = operation(&json!({"action": "inspect", "format": "deb"})).expect_err("no source");
        assert!(error.contains("source"), "{error}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_text_mode_is_read_as_octal_and_a_number_as_itself() {
        assert_eq!(parse_mode(None).unwrap(), 0o644);
        assert_eq!(parse_mode(Some(&Value::String("755".into()))).unwrap(), 0o755);
        assert_eq!(parse_mode(Some(&Value::String("0o644".into()))).unwrap(), 0o644);
        assert_eq!(parse_mode(Some(&json!(511))).unwrap(), 511);
        let error = parse_mode(Some(&Value::String("999".into()))).expect_err("not octal");
        assert!(error.contains("999"), "{error}");
    }

    /// A minimal unsigned PE image: an MZ header, a PE signature, one section
    /// and a zero certificate directory, the shape `sign_file` expects.
    fn synthetic_pe() -> Vec<u8> {
        let mut pe = vec![0u8; 600];
        for (index, byte) in pe.iter_mut().enumerate() {
            *byte = (index as u32).wrapping_mul(31).wrapping_add(7) as u8;
        }
        pe[0] = b'M';
        pe[1] = b'Z';
        pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        pe[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        pe[0x98..0x9a].copy_from_slice(&0x20bu16.to_le_bytes());
        pe[0x128..0x130].copy_from_slice(&[0u8; 8]);
        pe
    }
}