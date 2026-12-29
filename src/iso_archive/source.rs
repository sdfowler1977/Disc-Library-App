//! Reading the sector stream of a disc from a file or from an optical drive.
//!
//! A source hands the archive fixed-size sectors. The archive never assumes
//! a read succeeds: an optical disc can carry a damaged sector, and the
//! retry and fill policy is a runtime setting that decides what happens when
//! one does not.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Duration;

use super::layout::SectorLayout;

/// What the archive does with a sector it cannot read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillPolicy {
    /// Stop the run and report the unreadable sector.
    Fail,
    /// Write zero bytes in place of the unreadable sector.
    Zero,
    /// Repeat the bytes of the previous sector that was read.
    Repeat,
    /// Write one repeated byte in place of the unreadable sector.
    Pattern,
}

impl FillPolicy {
    /// Every policy name the archive accepts.
    pub const NAMES: &'static [&'static str] = &["fail", "zero", "repeat", "pattern"];

    /// The name of this policy.
    pub fn name(self) -> &'static str {
        match self {
            FillPolicy::Fail => "fail",
            FillPolicy::Zero => "zero",
            FillPolicy::Repeat => "repeat",
            FillPolicy::Pattern => "pattern",
        }
    }

    /// Parse a policy name.
    pub fn parse(name: &str) -> Option<FillPolicy> {
        match name.trim().to_ascii_lowercase().as_str() {
            "fail" | "abort" | "error" => Some(FillPolicy::Fail),
            "zero" | "zeros" => Some(FillPolicy::Zero),
            "repeat" | "repeat_previous" => Some(FillPolicy::Repeat),
            "pattern" | "byte" => Some(FillPolicy::Pattern),
            _ => None,
        }
    }
}

/// The retry and fill policy applied to every sector read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadPolicy {
    /// How many extra attempts a failed read gets.
    pub retry_count: u32,
    /// How long the archive waits between attempts.
    pub retry_backoff_ms: u64,
    /// What to do with a sector that stays unreadable.
    pub fill: FillPolicy,
    /// The byte written by the pattern policy.
    pub fill_pattern: u8,
}

impl Default for ReadPolicy {
    fn default() -> Self {
        Self {
            retry_count: 3,
            retry_backoff_ms: 0,
            fill: FillPolicy::Fail,
            fill_pattern: 0,
        }
    }
}

/// Where the sector stream comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    /// A file holding a dumped disc.
    File,
    /// An optical drive the operating system exposes as a device.
    Device,
}

impl SourceKind {
    /// The name of this source kind.
    pub fn name(self) -> &'static str {
        match self {
            SourceKind::File => "file",
            SourceKind::Device => "device",
        }
    }
}

/// A disc stream the archive reads from.
pub struct SectorSource {
    path: PathBuf,
    kind: SourceKind,
    layout: SectorLayout,
    sector_count: u64,
    file: Option<File>,
    device: Option<disc_os_ffi::dvd_css_io::DvdDriveIo>,
}

impl SectorSource {
    /// Open `path` as a sector stream.
    ///
    /// A path that names a character device or a drive node opens as an
    /// optical drive; anything else opens as a file holding a dumped disc.
    /// The framing is detected from the stream length unless the caller
    /// names one, and a drive always reads 2048-byte logical blocks because
    /// that is what the operating system exposes.
    pub fn open(path: &Path, layout: Option<SectorLayout>) -> Result<Self, String> {
        if is_device_path_hint(path) {
            return Self::open_device(path);
        }
        let metadata =
            std::fs::metadata(path).map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        let is_device = is_device_path(path, &metadata);
        if is_device {
            return Self::open_device(path);
        }
        if !metadata.is_file() {
            return Err(format!(
                "The source is neither a file nor a device: {}",
                path.display()
            ));
        }
        let len = metadata.len();
        let layout = match layout {
            Some(layout) => layout,
            None => SectorLayout::detect(len).ok_or_else(|| {
                format!(
                    "The stream length {len} does not fit a whole number of sectors; \
                     name the framing with \"layout\""
                )
            })?,
        };
        let sector_size = layout.sector_size() as u64;
        let file = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        Ok(Self {
            path: path.to_path_buf(),
            kind: SourceKind::File,
            layout,
            // A file that does not end on a sector boundary holds a partial
            // sector at its end, and that sector cannot be read; the fill
            // policy decides what goes in its place.
            sector_count: len.div_ceil(sector_size),
            file: Some(file),
            device: None,
        })
    }

    fn open_device(path: &Path) -> Result<Self, String> {
        let device = disc_os_ffi::dvd_css_io::DvdDriveIo::open(path)
            .map_err(|e| format!("Cannot open the optical drive {}: {e}", path.display()))?;
        let capacity = device
            .capacity()
            .map_err(|e| format!("Cannot read the capacity of {}: {e}", path.display()))?;
        let sector_size = disc_os_ffi::dvd_css_io::DVD_SECTOR_SIZE;
        let sector_count = sector_count_from_device_capacity(path, capacity, sector_size)?;
        Ok(Self {
            path: path.to_path_buf(),
            kind: SourceKind::Device,
            layout: SectorLayout::Logical2048,
            sector_count,
            file: None,
            device: Some(device),
        })
    }

    /// The path the stream comes from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether the stream comes from a file or from a drive.
    pub fn kind(&self) -> SourceKind {
        self.kind
    }

    /// The framing of the stream.
    pub fn layout(&self) -> SectorLayout {
        self.layout
    }

    /// The number of sectors the stream holds.
    pub fn sector_count(&self) -> u64 {
        self.sector_count
    }

    /// The number of bytes one sector holds.
    pub fn sector_size(&self) -> usize {
        self.layout.sector_size()
    }

    /// Read `sectors` sectors starting at `first_lba` into `buf`.
    ///
    /// `buf` must hold exactly `sectors` sectors. A read that fails is
    /// retried according to the policy. A sector that stays unreadable is
    /// reported, and the caller decides what to write in its place, so the
    /// decision stays in one place for every kind of source.
    pub fn read(
        &mut self,
        first_lba: u64,
        sectors: u64,
        buf: &mut [u8],
        policy: &ReadPolicy,
    ) -> Result<(), String> {
        let sector_size = self.sector_size();
        let want = sectors as usize * sector_size;
        if buf.len() != want {
            return Err(format!(
                "The read buffer holds {} bytes but {sectors} sectors need {want}",
                buf.len()
            ));
        }
        let mut attempt = 0u32;
        loop {
            let read = match self.kind {
                SourceKind::File => {
                    let file = self.file.as_mut().expect("a file source holds a file");
                    read_file_chunk(file, first_lba * sector_size as u64, buf)
                        .map_err(|error| format!("Cannot read sector {first_lba}: {error}"))?
                }
                SourceKind::Device => {
                    let device = self
                        .device
                        .as_ref()
                        .expect("a device source holds a device");
                    device.read_raw_sectors(first_lba, buf).unwrap_or(0)
                }
            };
            if read == want {
                return Ok(());
            }
            attempt += 1;
            if attempt > policy.retry_count {
                return Err(format!(
                    "Sector {first_lba} could not be read after {} attempts",
                    policy.retry_count + 1
                ));
            }
            if policy.retry_backoff_ms > 0 {
                std::thread::sleep(Duration::from_millis(policy.retry_backoff_ms));
            }
        }
    }

    /// Write the sectors a failed read left empty.
    ///
    /// The number of sectors that were filled is returned.
    pub fn fill(&self, sectors: u64, buf: &mut [u8], policy: &ReadPolicy, previous: &[u8]) -> u64 {
        fill_sectors(self.sector_size(), sectors, buf, policy, previous)
    }
}

/// Write the sectors a failed read left empty.
///
/// The fill policy decides what goes in place of a sector that could not be
/// read: nothing at all, zero bytes, the bytes of the previous sector, or
/// one repeated byte. The number of sectors that were filled is returned.
pub fn fill_sectors(
    sector_size: usize,
    sectors: u64,
    buf: &mut [u8],
    policy: &ReadPolicy,
    previous: &[u8],
) -> u64 {
    let sector_size = sector_size.max(1);
    match policy.fill {
        FillPolicy::Fail => 0,
        FillPolicy::Zero => {
            buf.fill(0);
            sectors
        }
        FillPolicy::Pattern => {
            buf.fill(policy.fill_pattern);
            sectors
        }
        FillPolicy::Repeat => {
            if previous.is_empty() {
                buf.fill(0);
            } else {
                for offset in (0..buf.len()).step_by(sector_size) {
                    let end = (offset + sector_size).min(buf.len());
                    let start = offset % previous.len();
                    let available = previous.len() - start;
                    let take = available.min(end - offset);
                    buf[offset..offset + take].copy_from_slice(&previous[start..start + take]);
                    for byte in &mut buf[offset + take..end] {
                        *byte = 0;
                    }
                }
            }
            sectors
        }
    }
}

/// Read as much of `buf` as the file holds from `offset`, retrying only on an
/// interrupted call.
fn read_file_chunk(file: &mut File, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
    file.seek(SeekFrom::Start(offset))?;
    let mut filled = 0usize;
    while filled < buf.len() {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(count) => filled += count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

/// Derive the sector count of an optical drive from its reported capacity in
/// bytes, refusing a zero-capacity drive so a drive dump never succeeds empty.
pub(crate) fn sector_count_from_device_capacity(
    path: &Path,
    capacity: u64,
    sector_size: usize,
) -> Result<u64, String> {
    let sector_size = u64::try_from(sector_size.max(1)).unwrap_or(2048);
    let sectors = capacity / sector_size;
    if sectors == 0 {
        return Err(format!(
            "The optical drive {} reports zero readable sectors (capacity {capacity} bytes)",
            path.display()
        ));
    }
    Ok(sectors)
}

/// Whether a path string directly names a platform optical device node even
/// before `std::fs::metadata` is called.
fn is_device_path_hint(path: &Path) -> bool {
    #[cfg(windows)]
    {
        let text = path.to_string_lossy().to_ascii_lowercase();
        if text.starts_with("\\\\.\\") && text.len() > 4 {
            return true;
        }
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
    false
}

/// Whether a path names an optical drive rather than a regular file.
fn is_device_path(path: &Path, metadata: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileTypeExt;
        if metadata.file_type().is_block_device() || metadata.file_type().is_char_device() {
            return true;
        }
        let text = path.to_string_lossy();
        if text.starts_with("/dev/sr") || text.starts_with("/dev/sg") {
            return true;
        }
    }
    #[cfg(windows)]
    {
        let _ = metadata;
        if is_device_path_hint(path) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_policies_round_trip() {
        for name in FillPolicy::NAMES {
            let policy = FillPolicy::parse(name).expect("a known policy name parses");
            assert_eq!(policy.name(), *name);
        }
        assert!(FillPolicy::parse("nonsense").is_none());
    }

    #[test]
    fn a_short_file_is_refused_and_the_fill_policy_decides() {
        let dir = std::env::temp_dir().join(format!("iso-archive-source-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        let path = dir.join("short.bin");
        std::fs::write(&path, vec![7u8; 1024]).expect("the scratch file is written");
        let mut source =
            SectorSource::open(&path, Some(SectorLayout::Logical2048)).expect("the source opens");
        let mut buf = vec![0u8; 2048 * 2];
        let policy = ReadPolicy {
            retry_count: 0,
            retry_backoff_ms: 0,
            fill: FillPolicy::Zero,
            fill_pattern: 0,
        };
        let error = source
            .read(0, 2, &mut buf, &policy)
            .expect_err("the short file is reported");
        assert!(error.contains("could not be read"));
        let filled = source.fill(2, &mut buf, &policy, &[]);
        assert_eq!(filled, 2);
        assert_eq!(&buf[..2048], &[0u8; 2048]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_repeat_policy_copies_the_previous_chunk() {
        let dir = std::env::temp_dir().join(format!("iso-archive-repeat-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        let path = dir.join("short.bin");
        std::fs::write(&path, vec![7u8; 1024]).expect("the scratch file is written");
        let source =
            SectorSource::open(&path, Some(SectorLayout::Logical2048)).expect("the source opens");
        let mut buf = vec![0u8; 2048 * 2];
        let policy = ReadPolicy {
            retry_count: 0,
            retry_backoff_ms: 0,
            fill: FillPolicy::Repeat,
            fill_pattern: 0,
        };
        let previous = vec![9u8; 2048];
        source.fill(2, &mut buf, &policy, &previous);
        assert_eq!(&buf[..2048], &[9u8; 2048]);
        assert_eq!(&buf[2048..], &[9u8; 2048]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_short_file_fails_under_the_fail_policy() {
        let dir = std::env::temp_dir().join(format!("iso-archive-fail-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("the scratch directory is created");
        let path = dir.join("short.bin");
        std::fs::write(&path, vec![7u8; 1024]).expect("the scratch file is written");
        let mut source =
            SectorSource::open(&path, Some(SectorLayout::Logical2048)).expect("the source opens");
        let mut buf = vec![0u8; 2048 * 2];
        let error = source
            .read(0, 2, &mut buf, &ReadPolicy::default())
            .expect_err("the fail policy stops the run");
        assert!(error.contains("could not be read"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn device_capacity_derives_sector_count_and_refuses_empty_drive() {
        let path = Path::new("/dev/sr0");
        assert_eq!(
            sector_count_from_device_capacity(path, 2048 * 350_000, 2048)
                .expect("positive capacity yields exact sector count"),
            350_000
        );
        let err = sector_count_from_device_capacity(path, 0, 2048)
            .expect_err("zero capacity must never report an empty dump");
        assert!(err.contains("zero readable sectors"), "{err}");
    }
}
