//! The AppImage type 2 container: a valid ELF executable with a squashfs
//! filesystem appended after its header. The runtime locates the appended
//! squashfs, loop-mounts it and execs `AppRun`; the builder here writes the
//! ELF header and the filesystem with the product's own squashfs code, so no
//! `appimagetool` or `mksquashfs` runs at build time.

use super::{squashfs, Package, R};

/// The size of the ELF header the AppImage carries before its filesystem.
const ELF_HEADER: usize = 64;

/// The AppImage magic at offset 8 of the ELF identification.
const APPIMAGE_MAGIC: [u8; 3] = *b"AI\x02";

/// The ELF identification magic every ELF container starts with.
const ELF_MAGIC: [u8; 4] = *b"\x7fELF";

/// The squashfs superblock magic the reader checks to find the filesystem.
const SQUASHFS_MAGIC: [u8; 4] = *b"hsqs";

/// The permission bits a squashfs mode may carry; the file-type bits live in
/// the inode kind, not the mode.
const PERMISSION_MASK: u32 = 0o7777;

/// Build the 64-byte ELF header: a valid ELF64 executable identification with
/// the AppImage magic at offset 8 and the x86-64 machine type.
fn elf_header() -> [u8; ELF_HEADER] {
    let mut header = [0u8; ELF_HEADER];
    header[0..4].copy_from_slice(&ELF_MAGIC);
    header[4] = 2; // ELF64
    header[5] = 1; // little-endian
    header[6] = 1; // ELF version
    header[7] = 0; // System V ABI
    header[8..11].copy_from_slice(&APPIMAGE_MAGIC);
    header[16..18].copy_from_slice(&2u16.to_le_bytes()); // e_type = ET_EXEC
    header[18..20].copy_from_slice(&62u16.to_le_bytes()); // e_machine = EM_X86_64
    header[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
    header[52..54].copy_from_slice(&(ELF_HEADER as u16).to_le_bytes()); // e_ehsize
    header[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    header[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
    header
}

/// Build a complete AppImage: the ELF header followed by the squashfs of the
/// package files. The runtime finds the filesystem at the appended offset.
pub fn build(pkg: &Package) -> R<Vec<u8>> {
    let entries: Vec<squashfs::SquashEntry> = pkg
        .files
        .iter()
        .map(|file| {
            let (data, kind) = match &file.linkto {
                Some(target) => (target.as_bytes(), squashfs::SquashKind::Symlink),
                None => (file.content.as_slice(), squashfs::SquashKind::File),
            };
            squashfs::SquashEntry {
                name: file.path.strip_prefix('/').unwrap_or(&file.path),
                data,
                kind,
                mode: file.mode & PERMISSION_MASK,
            }
        })
        .collect();
    let filesystem = squashfs::build(&entries)?;
    let mut out = Vec::with_capacity(ELF_HEADER + filesystem.len());
    out.extend_from_slice(&elf_header());
    out.extend_from_slice(&filesystem);
    Ok(out)
}

/// One file read back from an AppImage filesystem.
#[derive(Debug)]
pub struct ParsedAppImageFile {
    pub path: String,
    pub mode: u32,
    pub size: u64,
    pub symlink: bool,
}

/// One AppImage read back: its filesystem file list.
#[derive(Debug)]
pub struct ParsedAppImage {
    pub files: Vec<ParsedAppImageFile>,
}

/// Walk a parsed filesystem tree, collecting every non-directory node with its
/// full path from the mount root.
fn flatten(node: &squashfs::ParsedNode, prefix: &str, out: &mut Vec<ParsedAppImageFile>) {
    for child in &node.children {
        let path = if prefix.is_empty() {
            child.name.clone()
        } else {
            format!("{prefix}/{}", child.name)
        };
        match child.kind {
            squashfs::SquashKind::Dir => flatten(child, &path, out),
            _ => out.push(ParsedAppImageFile {
                path,
                mode: child.mode,
                size: child.data.len() as u64,
                symlink: child.kind == squashfs::SquashKind::Symlink,
            }),
        }
    }
}

/// Parse and verify an AppImage: the ELF magic, the AppImage magic at offset 8,
/// then the appended squashfs filesystem and its file list.
pub fn parse(data: &[u8]) -> R<ParsedAppImage> {
    if data.len() < ELF_HEADER + SQUASHFS_MAGIC.len() {
        return Err("The AppImage is shorter than its header and filesystem".into());
    }
    if data[0..4] != ELF_MAGIC {
        return Err("The AppImage does not start with the ELF magic".into());
    }
    if data[8..11] != APPIMAGE_MAGIC {
        return Err("The AppImage lacks the AppImage magic at offset 8".into());
    }
    let filesystem = &data[ELF_HEADER..];
    if filesystem.len() < SQUASHFS_MAGIC.len() || filesystem[0..4] != SQUASHFS_MAGIC {
        return Err("The AppImage carries no squashfs after its header".into());
    }
    let parsed = squashfs::parse(filesystem)?;
    let mut files = Vec::new();
    flatten(&parsed.root, "", &mut files);
    Ok(ParsedAppImage { files })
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
            description: "An AppImage.".into(),
            license: "Proprietary".into(),
            arch: "x86_64".into(),
            os: "linux".into(),
            maintainer: "Shawn Fowler <sdfowler1977@gmail.com>".into(),
            files: vec![
                PackageFile {
                    path: "/AppRun".into(),
                    mode: 0o755,
                    content: b"#!/bin/sh\nexec usr/bin/disc-library\n".to_vec(),
                    linkto: None,
                },
                PackageFile {
                    path: "/usr/bin/disc-library".into(),
                    mode: 0o755,
                    content: b"binary".to_vec(),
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
    fn a_built_appimage_round_trips_through_the_reader() {
        let pkg = sample();
        let data = build(&pkg).expect("the AppImage builds");
        let parsed = parse(&data).expect("the AppImage parses");
        assert_eq!(parsed.files.len(), 3);
        let apprun = parsed
            .files
            .iter()
            .find(|file| file.path == "AppRun")
            .expect("AppRun is listed");
        assert_eq!(apprun.mode, 0o755);
        assert!(!apprun.symlink);
        assert!(parsed.files.iter().any(|file| file.path == "usr/bin/disc-library"));
        assert!(parsed
            .files
            .iter()
            .any(|file| file.path == "usr/bin/disc-node" && file.symlink));
    }

    #[test]
    fn the_header_is_a_valid_elf_with_the_appimage_magic() {
        let data = build(&sample()).expect("the AppImage builds");
        assert_eq!(&data[0..4], b"\x7fELF");
        assert_eq!(data[4], 2); // ELF64
        assert_eq!(data[5], 1); // little-endian
        assert_eq!(&data[8..11], b"AI\x02");
        assert_eq!(u16::from_le_bytes([data[16], data[17]]), 2); // ET_EXEC
        assert_eq!(u16::from_le_bytes([data[18], data[19]]), 62); // EM_X86_64
        assert_eq!(u16::from_le_bytes([data[52], data[53]]), 64); // e_ehsize
        assert_eq!(&data[64..68], b"hsqs");
    }

    #[test]
    fn a_missing_appimage_magic_is_rejected() {
        let mut data = build(&sample()).expect("the AppImage builds");
        data[8] = b'X';
        let error = parse(&data).expect_err("the broken magic is rejected");
        assert!(error.contains("magic"), "{error}");
    }

    #[test]
    fn a_missing_squashfs_is_rejected() {
        let mut data = build(&sample()).expect("the AppImage builds");
        // Truncate the filesystem away, leaving only the header.
        data.truncate(ELF_HEADER);
        let error = parse(&data).expect_err("the bare header is rejected");
        assert!(error.contains("squashfs") || error.contains("shorter"), "{error}");
    }
}