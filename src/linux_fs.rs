// Never replace a movie if another writer publishes between verification and rename.
pub(crate) fn publish(part: &Path, end: &Path) -> R<()> {
    if disc_os_ffi::fs::rename_noreplace(part, end)? {
        return Ok(());
    }
    fs::hard_link(part, end).msg()?;
    if let Err(e)=fs::remove_file(part){
        let _=fs::remove_file(end);
        return Err(e.to_string())
    }
    Ok(())
}
fn reserve(path: &Path, n: u64) -> R<()> {
    let avail = disc_os_ffi::fs::available_disk_bytes(path)?;
    if avail < n.saturating_add(32 * 1024 * 1024) {
        return Err(format!(
            "Low space. Need {:.1} GB on {}",
            n as f64 / 1e9,
            path.display()
        ));
    }
    Ok(())
}
#[test]
fn publish_does_not_replace() {
    let d = std::env::temp_dir().join(id());
    fs::create_dir(&d).unwrap();
    let (part, end) = (d.join("part"), d.join("final"));
    fs::write(&part, "new").unwrap();
    fs::write(&end, "old").unwrap();
    assert!(publish(&part, &end).is_err());
    assert_eq!(fs::read_to_string(&end).unwrap(), "old");
    fs::remove_file(&end).unwrap();
    publish(&part, &end).unwrap();
    assert_eq!(fs::read_to_string(&end).unwrap(), "new");
    fs::remove_dir_all(d).unwrap();
}
