//! The Debian `.deb` container: an ar archive holding three members, the
//! `debian-binary` version marker, the `control.tar.gz` metadata tarball and
//! the `data.tar.gz` filesystem tarball. Everything is written with the
//! product's own ar, tar and deflate code, so no `dpkg-deb` runs at build time.

use super::{archive, deflate, digest, tar, Package, R};

/// The bytes of the `debian-binary` member: the archive format version.
const DEBIAN_BINARY: &[u8] = b"2.0\n";

/// The ar member name of the metadata tarball.
const CONTROL_MEMBER: &str = "control.tar.gz";

/// The ar member name of the filesystem tarball.
const DATA_MEMBER: &str = "data.tar.gz";

/// Strip the leading slash so a package path becomes a tar member name.
fn member_name(path: &str) -> &str {
    path.strip_prefix('/').unwrap_or(path)
}

/// Map a package architecture onto the name the Debian control file carries.
fn deb_arch(arch: &str) -> &str {
    match arch {
        "x86_64" => "amd64",
        "aarch64" | "arm_64" | "arm64" => "arm64",
        "noarch" | "all" => "all",
        other => other,
    }
}

/// Build the Debian control file: the fixed fields, then the description with
/// every continuation line prefixed by a single space as the format requires.
fn control_file(pkg: &Package) -> String {
    let version = if pkg.release.is_empty() {
        pkg.version.clone()
    } else {
        format!("{}-{}", pkg.version, pkg.release)
    };
    let mut out = String::new();
    out.push_str(&format!("Package: {}\n", pkg.name));
    out.push_str(&format!("Version: {}\n", version));
    out.push_str("Section: utils\n");
    out.push_str("Priority: optional\n");
    out.push_str(&format!("Architecture: {}\n", deb_arch(&pkg.arch)));
    out.push_str(&format!("Maintainer: {}\n", pkg.maintainer));
    out.push_str(&format!("Description: {}\n", pkg.summary));
    for line in pkg.description.lines() {
        if line.is_empty() {
            out.push_str(" .\n");
        } else {
            out.push_str(" ");
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Build the `md5sums` member: one `<md5>  <path>` line per regular file,
/// sorted by path so the member is deterministic.
fn md5sums_file(pkg: &Package) -> String {
    let mut rows: Vec<(&str, [u8; 16])> = pkg
        .files
        .iter()
        .filter(|file| file.linkto.is_none())
        .map(|file| (member_name(&file.path), digest::md5(&file.content)))
        .collect();
    rows.sort_by_key(|(name, _)| *name);
    let mut out = String::new();
    for (name, sum) in rows {
        out.push_str(&digest::hex(&sum));
        out.push_str("  ");
        out.push_str(name);
        out.push('\n');
    }
    out
}

/// The tar entries of the data tarball: one per package file, a symlink for a
/// `linkto` file and a regular file otherwise.
fn data_entries(pkg: &Package) -> Vec<tar::TarEntry<'_>> {
    pkg.files
        .iter()
        .map(|file| {
            let (data, kind) = match &file.linkto {
                Some(target) => (target.as_bytes(), tar::TarKind::Symlink),
                None => (file.content.as_slice(), tar::TarKind::File),
            };
            tar::TarEntry {
                name: member_name(&file.path),
                data,
                kind,
                mode: file.mode,
            }
        })
        .collect()
}

/// Build a complete `.deb`: the ar archive of the version marker, the control
/// tarball and the data tarball, each compressed with the product's deflate.
pub fn build(pkg: &Package) -> R<Vec<u8>> {
    let control = control_file(pkg);
    let md5sums = md5sums_file(pkg);
    let control_entries = vec![
        tar::TarEntry {
            name: "control",
            data: control.as_bytes(),
            kind: tar::TarKind::File,
            mode: 0o644,
        },
        tar::TarEntry {
            name: "md5sums",
            data: md5sums.as_bytes(),
            kind: tar::TarKind::File,
            mode: 0o644,
        },
    ];
    let control_tar = tar::build(&control_entries);
    let control_gz = deflate::gzip(&control_tar);
    let data_tar = tar::build(&data_entries(pkg));
    let data_gz = deflate::gzip(&data_tar);
    let members = vec![
        archive::ArMember {
            name: "debian-binary",
            data: DEBIAN_BINARY,
            mode: 0o100644,
        },
        archive::ArMember {
            name: CONTROL_MEMBER,
            data: &control_gz,
            mode: 0o100644,
        },
        archive::ArMember {
            name: DATA_MEMBER,
            data: &data_gz,
            mode: 0o100644,
        },
    ];
    Ok(archive::build(&members))
}

/// One file read back from a `.deb` data tarball.
#[derive(Debug)]
pub struct ParsedDebFile {
    pub path: String,
    pub mode: u32,
    pub size: u64,
    pub symlink: bool,
}

/// One `.deb` read back: the control fields and the data file list.
#[derive(Debug)]
pub struct ParsedDeb {
    pub name: String,
    pub version: String,
    pub architecture: String,
    pub maintainer: String,
    pub description: String,
    pub files: Vec<ParsedDebFile>,
}

/// Read a control file into a map, folding continuation lines (those that
/// begin with a space) back into the field they continue.
fn parse_control(text: &str) -> Vec<(String, String)> {
    let mut fields: Vec<(String, String)> = Vec::new();
    for line in text.lines() {
        if line.starts_with(' ') || line.starts_with('\t') {
            if let Some(last) = fields.last_mut() {
                last.1.push('\n');
                last.1.push_str(line.trim_start());
            }
            continue;
        }
        match line.split_once(": ") {
            Some((key, value)) => fields.push((key.to_owned(), value.to_owned())),
            None => {
                if let Some((key, value)) = line.split_once(':') {
                    fields.push((key.to_owned(), value.trim_start().to_owned()));
                }
            }
        }
    }
    fields
}

fn field<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
}

/// Parse and verify a `.deb`: the ar members, the version marker, the control
/// fields and the data file list, checking the `md5sums` member against the
/// data tarball it describes.
pub fn parse(data: &[u8]) -> R<ParsedDeb> {
    let members = archive::parse(data)?;
    let binary = members
        .iter()
        .find(|member| member.name == "debian-binary")
        .ok_or("The .deb carries no debian-binary member")?;
    if binary.data != DEBIAN_BINARY {
        return Err(format!(
            "The debian-binary member reads {:?}, expected {:?}",
            String::from_utf8_lossy(&binary.data),
            String::from_utf8_lossy(DEBIAN_BINARY)
        ));
    }
    let control_gz = members
        .iter()
        .find(|member| member.name == CONTROL_MEMBER)
        .ok_or("The .deb carries no control.tar.gz member")?;
    let data_gz = members
        .iter()
        .find(|member| member.name == DATA_MEMBER)
        .ok_or("The .deb carries no data.tar.gz member")?;
    let control_tar = deflate::gunzip(&control_gz.data)?;
    let control_entries = tar::parse(&control_tar)?;
    let control_text = control_entries
        .iter()
        .find(|entry| entry.name == "control" || entry.name == "./control")
        .map(|entry| String::from_utf8_lossy(&entry.data).to_string())
        .ok_or("The control tarball carries no control file")?;
    let fields = parse_control(&control_text);

    let data_tar = deflate::gunzip(&data_gz.data)?;
    let data_entries = tar::parse(&data_tar)?;

    // Verify the md5sums member against the data tarball when present.
    if let Some(sum_entry) = data_entries
        .iter()
        .find(|entry| entry.name == "md5sums" || entry.name.ends_with("/md5sums"))
        .or_else(|| {
            control_entries
                .iter()
                .find(|entry| entry.name == "md5sums" || entry.name == "./md5sums")
        })
    {
        let expected = String::from_utf8_lossy(&sum_entry.data).to_string();
        let mut computed = String::new();
        let mut rows: Vec<(String, String)> = data_entries
            .iter()
            .filter(|entry| entry.kind == tar::TarKind::File)
            .map(|entry| {
                (
                    entry.name.clone(),
                    digest::hex(&digest::md5(&entry.data)),
                )
            })
            .collect();
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, sum) in rows {
            computed.push_str(&sum);
            computed.push_str("  ");
            computed.push_str(&name);
            computed.push('\n');
        }
        if computed.trim() != expected.trim() {
            return Err("The md5sums member does not match the data tarball".into());
        }
    }

    let mut files = Vec::new();
    for entry in &data_entries {
        if entry.name == "md5sums" || entry.name.ends_with("/md5sums") {
            continue;
        }
        files.push(ParsedDebFile {
            path: entry.name.clone(),
            mode: entry.mode,
            size: entry.data.len() as u64,
            symlink: entry.kind == tar::TarKind::Symlink,
        });
    }

    Ok(ParsedDeb {
        name: field(&fields, "Package").unwrap_or_default().to_owned(),
        version: field(&fields, "Version").unwrap_or_default().to_owned(),
        architecture: field(&fields, "Architecture").unwrap_or_default().to_owned(),
        maintainer: field(&fields, "Maintainer").unwrap_or_default().to_owned(),
        description: field(&fields, "Description").unwrap_or_default().to_owned(),
        files,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packaging::PackageFile;

    fn sample() -> Package {
        Package {
            name: "disc-library".into(),
            version: "0.4.41".into(),
            release: "1".into(),
            summary: "Optical disc engine".into(),
            description: "Line one.\nLine two.".into(),
            license: "Proprietary".into(),
            arch: "x86_64".into(),
            os: "linux".into(),
            maintainer: "Shawn Fowler <sdfowler1977@gmail.com>".into(),
            files: vec![
                PackageFile {
                    path: "/usr/bin/disc-library".into(),
                    mode: 0o755,
                    content: b"#!/bin/sh\nexec disc-node\n".to_vec(),
                    linkto: None,
                },
                PackageFile {
                    path: "/usr/share/disc-library/readme.txt".into(),
                    mode: 0o644,
                    content: b"hello".to_vec(),
                    linkto: None,
                },
                PackageFile {
                    path: "/usr/bin/disc-node".into(),
                    mode: 0o777,
                    content: Vec::new(),
                    linkto: Some("disc-library".into()),
                },
            ],
        }
    }

    #[test]
    fn a_built_deb_round_trips_through_the_reader() {
        let pkg = sample();
        let data = build(&pkg).expect("the deb builds");
        let parsed = parse(&data).expect("the deb parses");
        assert_eq!(parsed.name, "disc-library");
        assert_eq!(parsed.version, "0.4.41-1");
        assert_eq!(parsed.architecture, "amd64");
        assert_eq!(parsed.maintainer, "Shawn Fowler <sdfowler1977@gmail.com>");
        assert_eq!(parsed.files.len(), 3);
        let bin = parsed
            .files
            .iter()
            .find(|file| file.path == "usr/bin/disc-library")
            .expect("the binary is listed");
        assert_eq!(bin.mode, 0o755);
        assert!(!bin.symlink);
        let link = parsed
            .files
            .iter()
            .find(|file| file.path == "usr/bin/disc-node")
            .expect("the symlink is listed");
        assert!(link.symlink);
    }

    #[test]
    fn the_control_file_carries_the_description_continuation() {
        let pkg = sample();
        let control = control_file(&pkg);
        assert!(control.contains("Package: disc-library\n"));
        assert!(control.contains("Version: 0.4.41-1\n"));
        assert!(control.contains("Architecture: amd64\n"));
        assert!(control.contains("Description: Optical disc engine\n"));
        assert!(control.contains(" Line one.\n"));
        assert!(control.contains(" Line two.\n"));
    }

    #[test]
    fn the_ar_members_carry_the_version_marker() {
        let data = build(&sample()).expect("the deb builds");
        let members = archive::parse(&data).expect("the ar parses");
        let names: Vec<&str> = members.iter().map(|member| member.name.as_str()).collect();
        assert_eq!(names, vec!["debian-binary", "control.tar.gz", "data.tar.gz"]);
        assert_eq!(&members[0].data[..], b"2.0\n");
    }

    #[test]
    fn a_flipped_data_byte_breaks_the_md5sums() {
        let pkg = sample();
        let data = build(&pkg).expect("the deb builds");
        // The data tarball is the last ar member; flip a byte inside it so the
        // gunzipped data no longer matches the control tarball's md5sums.
        let members = archive::parse(&data).expect("the ar parses");
        let data_gz = members
            .iter()
            .find(|member| member.name == DATA_MEMBER)
            .expect("the data member");
        let mut raw = deflate::gunzip(&data_gz.data).expect("the data gunzips");
        raw[520] ^= 0x01;
        let regzipped = deflate::gzip(&raw);
        // Rebuild the ar archive with the altered data tarball.
        let control_gz = members
            .iter()
            .find(|member| member.name == CONTROL_MEMBER)
            .expect("the control member");
        let rebuilt = archive::build(&[
            archive::ArMember {
                name: "debian-binary",
                data: DEBIAN_BINARY,
                mode: 0o100644,
            },
            archive::ArMember {
                name: CONTROL_MEMBER,
                data: &control_gz.data,
                mode: 0o100644,
            },
            archive::ArMember {
                name: DATA_MEMBER,
                data: &regzipped,
                mode: 0o100644,
            },
        ]);
        let error = parse(&rebuilt).expect_err("the flipped byte breaks the md5sums");
        assert!(error.contains("md5sums"), "{error}");
    }

    #[test]
    fn the_deb_arch_maps_every_package_arch() {
        assert_eq!(deb_arch("x86_64"), "amd64");
        assert_eq!(deb_arch("aarch64"), "arm64");
        assert_eq!(deb_arch("noarch"), "all");
    }
}