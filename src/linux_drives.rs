// Enumerate all kernel optical devices. Read only mounted optical media.
fn mount_path(s: &str) -> PathBuf {
    PathBuf::from(
        s.replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\134", "\\"),
    )
}
fn mounted_media() -> Vec<(PathBuf, PathBuf)> {
    fs::read_to_string("/proc/self/mounts")
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let mut f = line.split_whitespace();
            let dev = mount_path(f.next()?);
            let root = mount_path(f.next()?);
            if dev.starts_with("/dev") && matches!(f.next()?, "iso9660" | "udf" | "fuse.udf") {
                Some((dev.canonicalize().unwrap_or(dev), root))
            } else {
                None
            }
        })
        .collect()
}
fn linux_volume(dev: &Path, root: &Path) -> Drive {
    use std::hash::{Hash, Hasher};
    let k = kind(root);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    let mut label = root
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .to_string();
    for ent in fs::read_dir("/dev/disk/by-label")
        .into_iter()
        .flatten()
        .flatten()
    {
        if !dev.as_os_str().is_empty() && ent.path().canonicalize().ok().as_deref() == Some(dev) {
            label = ent.file_name().to_string_lossy().replace("\\x20", " ");
            break;
        }
    }
    label.hash(&mut hasher);
    for index in ["VIDEO_TS/VIDEO_TS.IFO", "BDMV/index.bdmv"] {
        if let Ok(file) = File::open(root.join(index)) {
            let mut data = Vec::new();
            let _ = file.take(65536).read_to_end(&mut data);
            data.hash(&mut hasher)
        }
    }
    let key = if k.is_empty() {
        String::new()
    } else {
        format!("{:016x}-{label}", hasher.finish())
    };
    Drive {
        root: root.into(),
        label,
        key,
        kind: if k.is_empty() {
            "Unrecognized".into()
        } else {
            k
        },
    }
}
pub fn drives() -> Vec<Drive> {
    let mounts = mounted_media();
    let mut out = vec![];
    for e in fs::read_dir("/sys/class/block")
        .into_iter()
        .flatten()
        .flatten()
    {
        if !fs::read_to_string(e.path().join("device/type")).is_ok_and(|s| s.trim() == "5") {
            continue;
        }
        let dev = PathBuf::from("/dev").join(e.file_name());
        if let Some((_, root)) = mounts.iter().find(|(d, _)| d == &dev) {
            out.push(linux_volume(&dev, root));
        } else {
            out.push(Drive {
                root: dev,
                ..Default::default()
            })
        }
    }
    for (dev, root) in mounts {
        if !out.iter().any(|d| d.root == root) {
            out.push(linux_volume(&dev, &root))
        }
    }
    // Explicit mounts also support optical drives passed into a VM or container.
    let roots_str = crate::overrides::resolve_mount_roots(&crate::overrides::load_extra_settings()).value;
    if !roots_str.is_empty() {
        let roots = std::ffi::OsString::from(roots_str);
        for root in std::env::split_paths(&roots).filter(|p| p.is_absolute() && p.is_dir()) {
            if !out.iter().any(|d| d.root == root) {
                out.push(linux_volume(Path::new(""), &root))
            }
        }
    }
    out.sort_by(|a, b| a.root.cmp(&b.root));
    out
}
pub fn eject(d: &Drive) -> R<()> {
    if d.key.is_empty() || !drives().contains(d) {
        return Err("Disc changed before eject".into());
    }
    let (dev, _) = mounted_media()
        .into_iter()
        .find(|(_, root)| root == &d.root)
        .ok_or("Eject the original DVD manually")?;
    let sys = PathBuf::from("/sys/class/block").join(dev.file_name().ok_or("Missing device")?);
    if fs::read_to_string(sys.join("device/type"))
        .unwrap_or_default()
        .trim()
        != "5"
    {
        return Err("Eject the original DVD manually".into());
    }
    if std::process::Command::new("eject")
        .arg(dev)
        .status()
        .msg()?
        .success()
    {
        Ok(())
    } else {
        Err("Please eject manually".into())
    }
}
#[test]
fn escaped_mount() {
    assert_eq!(
        mount_path("/media/Movie\\040Disc"),
        PathBuf::from("/media/Movie Disc")
    )
}
