//! Atomic, no-replace publication of a rendered picture.
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_PART: AtomicU64 = AtomicU64::new(0);
fn invalid_path() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, "invalid pixmap output path")
}

fn checked(path: &Path) -> io::Result<()> {
    if path.file_name().is_none() || path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(invalid_path());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn parent_handle(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    let mut dir = File::open(if path.is_absolute() { "/" } else { "." })?;
    for component in path.parent().ok_or_else(invalid_path)?.components() {
        match component {
            Component::Normal(name) => {
                let child = PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd())).join(name);
                let mut options = OpenOptions::new();
                options.read(true).custom_flags(0o400000 | 0o200000); // O_NOFOLLOW | O_DIRECTORY
                dir = options.open(child)?;
            }
            Component::ParentDir => return Err(invalid_path()),
            _ => {}
        }
    }
    Ok(dir)
}

#[cfg(not(target_os = "linux"))]
fn checked_parent(path: &Path) -> io::Result<PathBuf> {
    let mut current = if path.is_absolute() {
        PathBuf::new()
    } else {
        PathBuf::from(".")
    };
    for component in path.parent().ok_or_else(invalid_path)?.components() {
        current.push(component.as_os_str());
        let meta = fs::symlink_metadata(&current)?;
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if meta.file_attributes() & 0x400 != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "reparse point in output path",
                ));
            }
        }
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "non-directory in output path",
            ));
        }
    }
    Ok(path.parent().unwrap_or(Path::new(".")).to_path_buf())
}

fn stream(page: &super::RenderedPage, out: File) -> io::Result<()> {
    let pixels = (page.width as usize)
        .checked_mul(page.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(invalid_path)?;
    if page.width == 0 || page.height == 0 || page.bgra.len() != pixels {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid pixmap pixel count",
        ));
    }
    let mut out = BufWriter::new(out);
    write!(out, "P6\n{} {}\n255\n", page.width, page.height)?;
    let mut row = Vec::with_capacity(
        (page.width as usize)
            .checked_mul(3)
            .ok_or_else(invalid_path)?,
    );
    for source in page.bgra.chunks_exact(
        (page.width as usize)
            .checked_mul(4)
            .ok_or_else(invalid_path)?,
    ) {
        row.clear();
        for pixel in source.chunks_exact(4) {
            row.extend_from_slice(&[pixel[2], pixel[1], pixel[0]]);
        }
        out.write_all(&row)?;
    }
    out.flush()?;
    out.get_ref().sync_all()
}

pub(super) fn write_pixmap(page: &super::RenderedPage, path: &Path) -> io::Result<()> {
    checked(path)?;
    #[cfg(target_os = "linux")]
    let (dir, _guard) = {
        use std::os::fd::AsRawFd;
        let guard = parent_handle(path)?;
        (
            PathBuf::from(format!("/proc/self/fd/{}", guard.as_raw_fd())),
            guard,
        )
    };
    #[cfg(not(target_os = "linux"))]
    let dir = checked_parent(path)?;
    let name = path.file_name().ok_or_else(invalid_path)?;
    let dest = dir.join(name);
    match fs::symlink_metadata(&dest) {
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "pixmap output exists",
            ))
        }
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    #[cfg(target_os = "linux")]
    if let Ok(part) = disc_os_ffi::fs::anonymous_part(&_guard) {
        stream(page, part.try_clone()?)?;
        return disc_os_ffi::fs::publish_anonymous_part(&part, &_guard, name);
    }
    for _ in 0..128 {
        let id = NEXT_PART.fetch_add(1, Ordering::Relaxed);
        let part = dir.join(format!(".pixmap-{}-{id}.part", std::process::id()));
        let file = match OpenOptions::new().write(true).create_new(true).open(&part) {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        };
        let result = (|| {
            stream(page, file)?;
            #[cfg(target_os = "linux")]
            {
                if disc_os_ffi::fs::rename_noreplace(&part, &dest).map_err(io::Error::other)? {
                    return Ok(());
                }
            }
            #[cfg(windows)]
            {
                return disc_os_ffi::fs::publish_no_replace(&part, &dest).map_err(io::Error::other);
            }
            // hard_link is atomic and refuses an existing destination.
            fs::hard_link(&part, &dest)?;
            Ok(())
        })();
        let _ = fs::remove_file(&part);
        return result;
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "pixmap temporary names occupied",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn page() -> super::super::RenderedPage {
        super::super::RenderedPage {
            width: 1,
            height: 1,
            fps: 1,
            transparent: false,
            refresh_ms: 0,
            refreshes: 1,
            document_changes: 0,
            bgra: vec![3, 2, 1, 255],
            document: super::super::DocumentReport {
                source: String::new(),
                kind: String::new(),
                title: String::new(),
                bytes: 0,
                elements: 0,
                stylesheets: 0,
                rules: 0,
                declarations: 0,
                boxes: 0,
                pictures: Vec::new(),
                media: Vec::new(),
                unknown_elements: Vec::new(),
                scripts: 0,
            },
            audio: None,
            supported: Vec::new(),
            unsupported: Vec::new(),
            warnings: Vec::new(),
        }
    }
    fn folder() -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "pixmap-test-{}-{}",
            std::process::id(),
            NEXT_PART.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        path
    }
    #[test]
    fn output_is_complete_and_never_replaces_existing_data() {
        let dir = folder();
        let dest = dir.join("picture.ppm");
        write_pixmap(&page(), &dest).unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"P6\n1 1\n255\n\x01\x02\x03");
        assert_eq!(
            write_pixmap(&page(), &dest).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&dest).unwrap(), b"P6\n1 1\n255\n\x01\x02\x03");
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn rejects_parent_traversal_and_symlinks() {
        let dir = folder();
        assert!(write_pixmap(&page(), &dir.join("sub/../escape.ppm")).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let victim = dir.join("victim");
            fs::write(&victim, b"keep").unwrap();
            let target = dir.join("link.ppm");
            symlink(&victim, &target).unwrap();
            assert!(write_pixmap(&page(), &target).is_err());
            assert_eq!(fs::read(&victim).unwrap(), b"keep");
            let dangling = dir.join("dangling.ppm");
            symlink(dir.join("absent"), &dangling).unwrap();
            assert!(write_pixmap(&page(), &dangling).is_err());
            let linked_dir = dir.join("linked");
            symlink(&dir, &linked_dir).unwrap();
            assert!(write_pixmap(&page(), &linked_dir.join("escape.ppm")).is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn concurrent_publication_has_one_winner() {
        let dir = folder();
        let target = dir.join("race.ppm");
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let target = target.clone();
                std::thread::spawn(move || write_pixmap(&page(), &target))
            })
            .collect();
        assert_eq!(
            threads
                .into_iter()
                .filter(|t| t.join().unwrap().is_ok())
                .count(),
            1
        );
        assert_eq!(fs::read(&target).unwrap(), b"P6\n1 1\n255\n\x01\x02\x03");
        fs::remove_dir_all(dir).unwrap();
    }
}
