//! The QNAP QTS / QuTS hero QPKG container: a gzip-compressed tar of a staged
//! tree rooted at `qpkg.cfg`, the manifest QDK reads. The manifest is generated
//! from the package and validated against the fields QDK requires, so the
//! build needs no `qbuild` and the result carries no external tie.

use super::{deflate, tar, Package, R};

/// The manifest member every QPKG carries at the root of its tree.
const MANIFEST: &str = "qpkg.cfg";

/// The manifest fields QDK requires to be present and non-empty.
const REQUIRED_FIELDS: [&str; 5] = [
    "QPKG_NAME",
    "QPKG_VER",
    "QPKG_AUTHOR",
    "QPKG_LICENSE",
    "QPKG_SUMMARY",
];

/// Map a package architecture onto the name QTS carries in `QPKG_ARCH`.
fn qpkg_arch(arch: &str) -> &str {
    match arch {
        "aarch64" | "arm64" => "arm_64",
        other => other,
    }
}

/// Build the `qpkg.cfg` manifest from a package: the identity, authorship and
/// architecture QDK reads, one `KEY="VALUE"` line per field.
fn manifest(pkg: &Package) -> String {
    let name = pkg.name.replace(' ', "");
    let mut out = String::new();
    out.push_str(&format!("QPKG_NAME=\"{name}\"\n"));
    out.push_str(&format!("QPKG_DISPLAY_NAME=\"{}\"\n", pkg.name));
    out.push_str(&format!("QPKG_VER=\"{}\"\n", pkg.version));
    out.push_str(&format!("QPKG_AUTHOR=\"{}\"\n", pkg.maintainer));
    out.push_str(&format!("QPKG_LICENSE=\"{}\"\n", pkg.license));
    out.push_str(&format!("QPKG_SUMMARY=\"{}\"\n", pkg.summary));
    out.push_str(&format!("QPKG_ARCH=\"{}\"\n", qpkg_arch(&pkg.arch)));
    out
}

/// Parse a `qpkg.cfg` into its `KEY="VALUE"` fields, skipping comments and
/// blank lines and unquoting each value.
fn parse_manifest(text: &str) -> Vec<(String, String)> {
    let mut fields = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some(equals) = line.find('=') else {
            continue;
        };
        let key = line[..equals].trim().to_owned();
        let value = line[equals + 1..].trim();
        let value = value
            .strip_prefix('"')
            .and_then(|v| v.strip_suffix('"'))
            .unwrap_or(value);
        fields.push((key, value.to_owned()));
    }
    fields
}

/// Validate a `qpkg.cfg` manifest: every field QDK requires is present and
/// carries a non-empty value.
pub fn validate_manifest(text: &str) -> R<()> {
    let fields = parse_manifest(text);
    for required in REQUIRED_FIELDS {
        match fields.iter().find(|(key, _)| key == required) {
            Some((_, value)) if !value.is_empty() => {}
            _ => return Err(format!("The qpkg.cfg manifest carries no {required}")),
        }
    }
    Ok(())
}

/// Build a complete `.qpkg`: the `qpkg.cfg` manifest and the package files,
/// tarred and gzipped with the product's own code.
pub fn build(pkg: &Package) -> R<Vec<u8>> {
    let cfg = manifest(pkg);
    validate_manifest(&cfg)?;
    let mut entries: Vec<tar::TarEntry> = vec![tar::TarEntry {
        name: MANIFEST,
        data: cfg.as_bytes(),
        kind: tar::TarKind::File,
        mode: 0o644,
    }];
    entries.extend(pkg.files.iter().map(|file| {
        let (data, kind) = match &file.linkto {
            Some(target) => (target.as_bytes(), tar::TarKind::Symlink),
            None => (file.content.as_slice(), tar::TarKind::File),
        };
        tar::TarEntry {
            name: file.path.strip_prefix('/').unwrap_or(&file.path),
            data,
            kind,
            mode: file.mode,
        }
    }));
    let tree = tar::build(&entries);
    Ok(deflate::gzip(&tree))
}

/// One file read back from a QPKG tree.
#[derive(Debug)]
pub struct ParsedQpkgFile {
    pub path: String,
    pub mode: u32,
    pub size: u64,
    pub symlink: bool,
}

/// One QPKG read back: its manifest fields and file list.
#[derive(Debug)]
pub struct ParsedQpkg {
    pub manifest: Vec<(String, String)>,
    pub files: Vec<ParsedQpkgFile>,
}

/// Parse and verify a `.qpkg`: gunzip the tree, read `qpkg.cfg`, validate it
/// against the fields QDK requires, and list the staged files.
pub fn parse(data: &[u8]) -> R<ParsedQpkg> {
    let tree = deflate::gunzip(data)?;
    let entries = tar::parse(&tree)?;
    let manifest_entry = entries
        .iter()
        .find(|entry| entry.name == MANIFEST)
        .ok_or("The QPKG carries no qpkg.cfg manifest")?;
    let text = String::from_utf8_lossy(&manifest_entry.data).to_string();
    validate_manifest(&text)?;
    let manifest = parse_manifest(&text);
    let files = entries
        .iter()
        .filter(|entry| entry.name != MANIFEST)
        .map(|entry| ParsedQpkgFile {
            path: entry.name.clone(),
            mode: entry.mode,
            size: entry.data.len() as u64,
            symlink: entry.kind == tar::TarKind::Symlink,
        })
        .collect();
    Ok(ParsedQpkg { manifest, files })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packaging::PackageFile;

    fn sample() -> Package {
        Package {
            name: "Disc Library".into(),
            version: "0.4.41".into(),
            release: "1".into(),
            summary: "Optical disc engine".into(),
            description: "A NAS package.".into(),
            license: "Proprietary".into(),
            arch: "x86_64".into(),
            os: "linux".into(),
            maintainer: "Shawn Fowler <sdfowler1977@gmail.com>".into(),
            files: vec![
                PackageFile {
                    path: "/share/CACHEDEV1_DATA/.qpkg/DiscLibrary/shared/bin/disc-library".into(),
                    mode: 0o755,
                    content: b"binary".to_vec(),
                    linkto: None,
                },
                PackageFile {
                    path: "/share/CACHEDEV1_DATA/.qpkg/DiscLibrary/shared/bin/disc-node".into(),
                    mode: 0o777,
                    content: Vec::new(),
                    linkto: Some("disc-library".into()),
                },
            ],
        }
    }

    #[test]
    fn a_built_qpkg_round_trips_through_the_reader() {
        let pkg = sample();
        let data = build(&pkg).expect("the qpkg builds");
        let parsed = parse(&data).expect("the qpkg parses");
        let name = parsed
            .manifest
            .iter()
            .find(|(key, _)| key == "QPKG_NAME")
            .map(|(_, value)| value.as_str());
        assert_eq!(name, Some("DiscLibrary"));
        let ver = parsed
            .manifest
            .iter()
            .find(|(key, _)| key == "QPKG_VER")
            .map(|(_, value)| value.as_str());
        assert_eq!(ver, Some("0.4.41"));
        assert_eq!(parsed.files.len(), 2);
        assert!(parsed.files.iter().any(|file| file.symlink));
    }

    #[test]
    fn the_manifest_carries_the_required_fields() {
        let cfg = manifest(&sample());
        validate_manifest(&cfg).expect("the manifest validates");
        assert!(cfg.contains("QPKG_NAME=\"DiscLibrary\"\n"));
        assert!(cfg.contains("QPKG_DISPLAY_NAME=\"Disc Library\"\n"));
        assert!(cfg.contains("QPKG_VER=\"0.4.41\"\n"));
        assert!(cfg.contains("QPKG_ARCH=\"x86_64\"\n"));
    }

    #[test]
    fn a_manifest_missing_a_required_field_is_rejected() {
        let error = validate_manifest("QPKG_NAME=\"X\"\nQPKG_VER=\"1\"\n")
            .expect_err("the incomplete manifest is rejected");
        assert!(error.contains("QPKG_AUTHOR"), "{error}");
    }

    #[test]
    fn the_qpkg_arch_maps_aarch64_to_the_qts_name() {
        assert_eq!(qpkg_arch("aarch64"), "arm_64");
        assert_eq!(qpkg_arch("x86_64"), "x86_64");
    }
}