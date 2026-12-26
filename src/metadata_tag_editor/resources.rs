// Metadata parsers may run on several workers or concurrent server requests.
// Reserve from one pool, including retained buffers and the working copies
// needed for decoding, rebuilding and verification. Release a streaming window
// as soon as the corresponding copy finishes.
static RESIDENT: AtomicU64 = AtomicU64::new(0);
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);

struct Workspace {
    cancel: Arc<AtomicBool>,
    ceiling: u64,
    retained: AtomicU64,
    refused: AtomicBool,
}

impl Drop for Workspace {
    fn drop(&mut self) {
        RESIDENT.fetch_sub(*self.retained.get_mut(), Ordering::AcqRel);
    }
}

thread_local! {
    static CURRENT: std::cell::RefCell<Option<Arc<Workspace>>> = const { std::cell::RefCell::new(None) };
}

fn in_workspace<T>(space: Option<Arc<Workspace>>, task: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<Workspace>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.replace(self.0.take());
        }
    }
    let _restore = Restore(CURRENT.replace(space));
    task()
}

fn check_cancelled() -> R<()> {
    // Some optional legacy metadata parsers probe alternative layouts with
    // Option. A failed resource reservation must never look like missing tags.
    if CURRENT.with_borrow(|ctx| {
        ctx.as_ref()
            .is_some_and(|s| s.refused.load(Ordering::Acquire))
    }) {
        Err("Metadata allocation exceeded the active memory budget".into())
    } else if CURRENT.with_borrow(|ctx| {
        ctx.as_ref()
            .is_some_and(|s| s.cancel.load(Ordering::Acquire))
    }) {
        Err("Metadata operation cancelled".into())
    } else {
        Ok(())
    }
}

struct Reservation(u64);

impl Reservation {
    fn new(bytes: u64, label: &str) -> R<Self> {
        check_cancelled()?;
        let ceiling =
            CURRENT.with_borrow(|ctx| ctx.as_ref().map_or(UNBOUNDED_CEILING, |s| s.ceiling));
        if ceiling == UNBOUNDED_CEILING {
            return Ok(Self(0));
        }
        RESIDENT.try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            used.checked_add(bytes).filter(|total| *total <= ceiling)
        }).map_err(|used| {
            CURRENT.with_borrow(|ctx| {
                if let Some(space) = ctx { space.refused.store(true, Ordering::Release); }
            });
            format!(
            "The {label} needs {bytes} bytes with {used} reserved, exceeding the active memory budget ceiling ({ceiling} bytes)"
        )})?;
        Ok(Self(bytes))
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        RESIDENT.fetch_sub(self.0, Ordering::AcqRel);
    }
}

fn retain(bytes: u64, label: &str) -> R<()> {
    let mut charge = Reservation::new(bytes, label)?;
    CURRENT.with_borrow(|ctx| {
        if let Some(space) = ctx {
            space.retained.fetch_add(charge.0, Ordering::AcqRel);
            charge.0 = 0;
        }
    });
    Ok(())
}

fn reserve_entry<T>(entries: &mut Vec<T>, label: &str) -> R<()> {
    check_cancelled()?;
    if entries.len() == entries.capacity() {
        let extra = entries.len().max(1);
        let bytes = extra
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| format!("{label} size overflow"))?;
        retain(bytes as u64, label)?;
        entries
            .try_reserve_exact(extra)
            .map_err(|_| format!("Cannot allocate {label}"))?;
    }
    Ok(())
}

struct WorkerPermits(usize);

impl WorkerPermits {
    fn acquire(requested: usize) -> R<Self> {
        let cores = memory_budget::host_cpu_cores().max(1);
        loop {
            check_cancelled()?;
            let active = ACTIVE_WORKERS.load(Ordering::Acquire);
            let count = requested.min(cores.saturating_sub(active));
            if count == 0 {
                std::thread::park_timeout(std::time::Duration::from_millis(5));
            } else if ACTIVE_WORKERS
                .compare_exchange_weak(active, active + count, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(Self(count));
            }
        }
    }
}

impl Drop for WorkerPermits {
    fn drop(&mut self) {
        ACTIVE_WORKERS.fetch_sub(self.0, Ordering::Release);
    }
}

/// Canonical per-container codec engine families loaded on demand under R16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContainerCodecFamily {
    Wav = 0,
    Aiff = 1,
    Opus = 2,
    Packed = 3,
    Flac = 4,
    Mp3 = 5,
    Mp4 = 6,
    Matroska = 7,
}

impl ContainerCodecFamily {
    fn from_container(container: Container) -> Self {
        match container {
            Container::Wav => Self::Wav,
            Container::Aiff => Self::Aiff,
            Container::Opus => Self::Opus,
            Container::Packed => Self::Packed,
            Container::Flac => Self::Flac,
            Container::Mp3 => Self::Mp3,
            Container::Mp4 | Container::M4a | Container::Mov => Self::Mp4,
            Container::Mkv | Container::Webm => Self::Matroska,
        }
    }

    fn from_family_name(name: &str) -> Option<Self> {
        match name {
            "wav" => Some(Self::Wav),
            "aiff" => Some(Self::Aiff),
            "opus" => Some(Self::Opus),
            "wv" | "packed" => Some(Self::Packed),
            "flac" => Some(Self::Flac),
            "mp3" => Some(Self::Mp3),
            "mp4" | "m4a" | "mov" => Some(Self::Mp4),
            "matroska" | "mkv" | "webm" => Some(Self::Matroska),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    const fn module_key(self) -> &'static str {
        match self {
            Self::Wav => "metadata_tag_editor::codec::wav",
            Self::Aiff => "metadata_tag_editor::codec::aiff",
            Self::Opus => "metadata_tag_editor::codec::opus",
            Self::Packed => "metadata_tag_editor::codec::wv",
            Self::Flac => "metadata_tag_editor::codec::flac",
            Self::Mp3 => "metadata_tag_editor::codec::mp3",
            Self::Mp4 => "metadata_tag_editor::codec::mp4",
            Self::Matroska => "metadata_tag_editor::codec::matroska",
        }
    }

    const fn family_name(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Aiff => "aiff",
            Self::Opus => "opus",
            Self::Packed => "wv",
            Self::Flac => "flac",
            Self::Mp3 => "mp3",
            Self::Mp4 => "mp4",
            Self::Matroska => "matroska",
        }
    }
}

/// Public lookup of the canonical R16 `memory_budget` module key for a
/// container family (`wav`, `aiff`, `opus`, `wv`, `flac`, `mp3`, `mp4`, `matroska`).
pub fn codec_module_key_for_family(family: &str) -> Option<&'static str> {
    ContainerCodecFamily::from_family_name(family).map(ContainerCodecFamily::module_key)
}

type ReadTagsFn = fn(&mut File, u64, &IoBudget) -> R<TagMap>;
type ExtendedFieldsFn = fn(&Path, &IoBudget) -> R<Value>;
type WriteStreamFn =
    fn(&mut File, u64, &mut File, &TagChanges, &Options, &IoBudget, Option<&Value>) -> R<u64>;
type StripStreamFn = fn(&mut File, u64, &mut File, &IoBudget) -> R<u64>;

struct ContainerCodecVtable {
    read_tags: ReadTagsFn,
    extended_fields: ExtendedFieldsFn,
    write_stream: WriteStreamFn,
    strip_stream: StripStreamFn,
}

enum ContainerCodecState {
    Wav {
        info_fourccs: Box<[([u8; 4], &'static str)]>,
    },
    Aiff {
        chunk_ids: Box<[([u8; 4], &'static str)]>,
        id3_keys: Box<[&'static str]>,
    },
    Opus {
        ogg_crc32_table: Box<[u32; 256]>,
        vorbis_keys: Box<[&'static str]>,
    },
    Packed {
        ape_keys: Box<[&'static str]>,
    },
    Flac {
        vorbis_keys: Box<[&'static str]>,
    },
    Mp3 {
        frame_ids: Box<[([u8; 4], &'static str)]>,
        txxx_keys: Box<[&'static str]>,
    },
    Mp4 {
        ilst_atoms: Box<[([u8; 4], &'static str)]>,
        freeform_keys: Box<[&'static str]>,
    },
    Matroska {
        ebml_crc32_table: Box<[u32; 256]>,
        tag_names: Box<[&'static str]>,
    },
}

/// On-demand per-container metadata codec engine owning its container-specific
/// CRC lookup tables, tag/atom/frame tables, and bound format handler vtable.
/// Loaded lazily through R16 `memory_budget::load_module_shared` under a
/// canonical per-family key and reclaimed when unloaded or evicted.
struct ContainerCodecEngine {
    family: ContainerCodecFamily,
    module_key: &'static str,
    state: ContainerCodecState,
    vtable: ContainerCodecVtable,
    resident_bytes: u64,
}

static CODEC_ENGINE_RECLAMATIONS: AtomicU64 = AtomicU64::new(0);
static OGG_CRC_TABLE_HITS: AtomicU64 = AtomicU64::new(0);
static EBML_CRC_TABLE_HITS: AtomicU64 = AtomicU64::new(0);
static FAMILY_ACTIVE_LEASES: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
static ENGINE_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static ACTIVE_ENGINE: std::cell::RefCell<Option<Arc<ContainerCodecEngine>>> =
        const { std::cell::RefCell::new(None) };
}

/// Number of per-container metadata codec engines reclaimed on drop after
/// unload or LRU eviction under R16.
pub fn codec_engine_reclamations() -> u64 {
    CODEC_ENGINE_RECLAMATIONS.load(Ordering::Acquire)
}

/// Number of Ogg Opus and Matroska/EBML CRC-32 calculations executed using the
/// on-demand loaded container codec engines' lookup tables.
pub fn codec_crc_table_hits() -> (u64, u64) {
    (
        OGG_CRC_TABLE_HITS.load(Ordering::Acquire),
        EBML_CRC_TABLE_HITS.load(Ordering::Acquire),
    )
}

fn with_active_engine<T>(engine: &Arc<ContainerCodecEngine>, task: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<ContainerCodecEngine>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_ENGINE.replace(self.0.take());
        }
    }
    let _restore = Restore(ACTIVE_ENGINE.replace(Some(Arc::clone(engine))));
    task()
}

fn active_ogg_crc32(bytes: &[u8]) -> Option<u32> {
    ACTIVE_ENGINE.with_borrow(|slot| {
        let engine = slot.as_ref()?;
        let ContainerCodecState::Opus {
            ogg_crc32_table, ..
        } = &engine.state
        else {
            return None;
        };
        OGG_CRC_TABLE_HITS.fetch_add(1, Ordering::Relaxed);
        let mut crc = 0u32;
        for &byte in bytes {
            let idx = ((crc >> 24) as u8 ^ byte) as usize;
            crc = (crc << 8) ^ ogg_crc32_table[idx];
        }
        Some(crc)
    })
}

fn active_ebml_crc32_update(mut crc: u32, bytes: &[u8]) -> Option<u32> {
    ACTIVE_ENGINE.with_borrow(|slot| {
        let engine = slot.as_ref()?;
        let ContainerCodecState::Matroska {
            ebml_crc32_table, ..
        } = &engine.state
        else {
            return None;
        };
        EBML_CRC_TABLE_HITS.fetch_add(1, Ordering::Relaxed);
        for &byte in bytes {
            let idx = ((crc as u8) ^ byte) as usize;
            crc = (crc >> 8) ^ ebml_crc32_table[idx];
        }
        Some(crc)
    })
}

impl Drop for ContainerCodecEngine {
    fn drop(&mut self) {
        CODEC_ENGINE_RECLAMATIONS.fetch_add(1, Ordering::Release);
    }
}

fn build_ogg_crc32_table() -> Box<[u32; 256]> {
    let mut table = Box::new([0u32; 256]);
    for n in 0..256u32 {
        let mut c = n << 24;
        for _ in 0..8 {
            c = (c << 1) ^ if c & 0x8000_0000 != 0 { 0x04C1_1DB7 } else { 0 };
        }
        table[n as usize] = c;
    }
    table
}

fn build_ebml_crc32_table() -> Box<[u32; 256]> {
    let mut table = Box::new([0u32; 256]);
    for n in 0..256u32 {
        let mut c = n;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        table[n as usize] = c;
    }
    table
}

fn write_wav_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    _options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_wav_stream(src, file_len, dst, changes, budget, fields)
}

fn write_aiff_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_aiff_stream(src, file_len, dst, changes, &options.language, budget, fields)
}

fn write_opus_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    _options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_opus_stream(src, file_len, dst, changes, budget, fields)
}

fn write_packed_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    _options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_packed_stream(src, file_len, dst, changes, budget, fields)
}

fn write_flac_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    _options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_flac_stream(src, file_len, dst, changes, budget, fields)
}

fn write_mp3_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_mp3_stream(src, file_len, dst, changes, &options.language, budget, fields)
}

fn write_mp4_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    _options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_mp4_stream(src, file_len, dst, changes, budget, fields)
}

fn write_mkv_dispatch(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    _options: &Options,
    budget: &IoBudget,
    fields: Option<&Value>,
) -> R<u64> {
    write_mkv_stream(src, file_len, dst, changes, budget, fields)
}

impl ContainerCodecEngine {
    fn estimated_bytes(family: ContainerCodecFamily) -> u64 {
        let base = std::mem::size_of::<Self>() as u64;
        let state_bytes: u64 = match family {
            ContainerCodecFamily::Opus => {
                (256 * std::mem::size_of::<u32>() + TAGS.len() * std::mem::size_of::<&str>()) as u64
            }
            ContainerCodecFamily::Matroska => {
                (256 * std::mem::size_of::<u32>() + TAGS.len() * std::mem::size_of::<&str>()) as u64
            }
            ContainerCodecFamily::Wav => (16 * std::mem::size_of::<([u8; 4], &str)>()) as u64,
            ContainerCodecFamily::Aiff => {
                (8 * std::mem::size_of::<([u8; 4], &str)>()
                    + 25 * std::mem::size_of::<&str>()) as u64
            }
            ContainerCodecFamily::Packed | ContainerCodecFamily::Flac => {
                (TAGS.len() * std::mem::size_of::<&str>()) as u64
            }
            ContainerCodecFamily::Mp3 => {
                (20 * std::mem::size_of::<([u8; 4], &str)>()
                    + 12 * std::mem::size_of::<&str>()) as u64
            }
            ContainerCodecFamily::Mp4 => {
                (24 * std::mem::size_of::<([u8; 4], &str)>()
                    + 12 * std::mem::size_of::<&str>()) as u64
            }
        };
        base + state_bytes
    }

    fn build(family: ContainerCodecFamily) -> Self {
        let module_key = family.module_key();
        let resident_bytes = Self::estimated_bytes(family);
        let (state, vtable) = match family {
            ContainerCodecFamily::Wav => (
                ContainerCodecState::Wav {
                    info_fourccs: vec![
                        (*b"INAM", "title"),
                        (*b"IART", "artist"),
                        (*b"IPRD", "album"),
                        (*b"ICRD", "date"),
                        (*b"IGNR", "genre"),
                        (*b"ICMT", "comment"),
                        (*b"ICOP", "copyright"),
                        (*b"IAAR", "album_artist"),
                        (*b"IMUS", "composer"),
                        (*b"ISBJ", "subtitle"),
                        (*b"IGRP", "grouping"),
                        (*b"IPUB", "publisher"),
                        (*b"ISRC", "isrc"),
                        (*b"IDSC", "synopsis"),
                    ]
                    .into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_wav_tags_file,
                    extended_fields: wav_fields,
                    write_stream: write_wav_dispatch,
                    strip_stream: strip_wav_stream,
                },
            ),
            ContainerCodecFamily::Aiff => (
                ContainerCodecState::Aiff {
                    chunk_ids: vec![
                        (*b"NAME", "title"),
                        (*b"AUTH", "artist"),
                        (*b"(c) ", "copyright"),
                        (*b"ANNO", "comment"),
                        (*b"ID3 ", "id3v2"),
                    ]
                    .into_boxed_slice(),
                    id3_keys: TAGS
                        .iter()
                        .copied()
                        .filter(|t| !matches!(*t, "show" | "season" | "episode"))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_aiff_tags_file,
                    extended_fields: aiff_fields,
                    write_stream: write_aiff_dispatch,
                    strip_stream: strip_aiff_stream,
                },
            ),
            ContainerCodecFamily::Opus => (
                ContainerCodecState::Opus {
                    ogg_crc32_table: build_ogg_crc32_table(),
                    vorbis_keys: TAGS
                        .iter()
                        .copied()
                        .filter(|t| !matches!(*t, "show" | "season" | "episode"))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_opus_tags_file,
                    extended_fields: opus_fields,
                    write_stream: write_opus_dispatch,
                    strip_stream: strip_opus_stream,
                },
            ),
            ContainerCodecFamily::Packed => (
                ContainerCodecState::Packed {
                    ape_keys: TAGS
                        .iter()
                        .copied()
                        .filter(|t| !matches!(*t, "show" | "season" | "episode"))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_packed_tags_file,
                    extended_fields: packed_fields,
                    write_stream: write_packed_dispatch,
                    strip_stream: strip_packed_stream,
                },
            ),
            ContainerCodecFamily::Flac => (
                ContainerCodecState::Flac {
                    vorbis_keys: TAGS
                        .iter()
                        .copied()
                        .filter(|t| !matches!(*t, "show" | "season" | "episode"))
                        .collect::<Vec<_>>()
                        .into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_flac_tags_file,
                    extended_fields: flac_fields,
                    write_stream: write_flac_dispatch,
                    strip_stream: strip_flac_stream,
                },
            ),
            ContainerCodecFamily::Mp3 => (
                ContainerCodecState::Mp3 {
                    frame_ids: vec![
                        (*b"TIT2", "title"),
                        (*b"TPE1", "artist"),
                        (*b"TALB", "album"),
                        (*b"TPE2", "album_artist"),
                        (*b"TCOM", "composer"),
                        (*b"TPE3", "conductor"),
                        (*b"TDRC", "date"),
                        (*b"TCON", "genre"),
                        (*b"COMM", "comment"),
                        (*b"TRCK", "track"),
                        (*b"TPOS", "disc"),
                        (*b"TIT3", "subtitle"),
                        (*b"TIT1", "grouping"),
                        (*b"TPUB", "publisher"),
                        (*b"TBPM", "bpm"),
                        (*b"TSRC", "isrc"),
                        (*b"USLT", "lyrics"),
                        (*b"TCOP", "copyright"),
                        (*b"TLAN", "language"),
                        (*b"TSOT", "sort_title"),
                        (*b"TSOP", "sort_artist"),
                        (*b"TSOA", "sort_album"),
                    ]
                    .into_boxed_slice(),
                    txxx_keys: vec!["CATALOGNUMBER", "NETWORK", "SYNOPSIS"].into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_mp3_tags_file,
                    extended_fields: mp3_fields,
                    write_stream: write_mp3_dispatch,
                    strip_stream: strip_mp3_stream,
                },
            ),
            ContainerCodecFamily::Mp4 => (
                ContainerCodecState::Mp4 {
                    ilst_atoms: vec![
                        (*b"\xa9nam", "title"),
                        (*b"\xa9ART", "artist"),
                        (*b"\xa9alb", "album"),
                        (*b"aART", "album_artist"),
                        (*b"\xa9wrt", "composer"),
                        (*b"\xa9day", "date"),
                        (*b"\xa9gen", "genre"),
                        (*b"\xa9cmt", "comment"),
                        (*b"trkn", "track"),
                        (*b"disk", "disc"),
                        (*b"tvsh", "show"),
                        (*b"tvsn", "season"),
                        (*b"tves", "episode"),
                        (*b"tvnn", "network"),
                        (*b"cprt", "copyright"),
                        (*b"\xa9grp", "grouping"),
                        (*b"tmpo", "bpm"),
                        (*b"\xa9lyr", "lyrics"),
                        (*b"ldes", "synopsis"),
                        (*b"sonm", "sort_title"),
                        (*b"soar", "sort_artist"),
                        (*b"soal", "sort_album"),
                    ]
                    .into_boxed_slice(),
                    freeform_keys: vec!["CONDUCTOR", "SUBTITLE", "PUBLISHER", "ISRC", "CATALOGNUMBER"]
                        .into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_mp4_tags_file,
                    extended_fields: mp4_fields,
                    write_stream: write_mp4_dispatch,
                    strip_stream: strip_mp4_stream,
                },
            ),
            ContainerCodecFamily::Matroska => (
                ContainerCodecState::Matroska {
                    ebml_crc32_table: build_ebml_crc32_table(),
                    tag_names: TAGS.to_vec().into_boxed_slice(),
                },
                ContainerCodecVtable {
                    read_tags: read_mkv_tags_file,
                    extended_fields: mkv_fields,
                    write_stream: write_mkv_dispatch,
                    strip_stream: strip_mkv_stream,
                },
            ),
        };
        Self {
            family,
            module_key,
            state,
            vtable,
            resident_bytes,
        }
    }

    fn supports_tag(&self, tag: &str) -> bool {
        match &self.state {
            ContainerCodecState::Wav { info_fourccs } => {
                info_fourccs.iter().any(|(_, name)| *name == tag)
            }
            ContainerCodecState::Aiff { chunk_ids, id3_keys } => {
                chunk_ids.iter().any(|(_, name)| *name == tag) || id3_keys.contains(&tag)
            }
            ContainerCodecState::Opus { vorbis_keys, .. } => vorbis_keys.contains(&tag),
            ContainerCodecState::Packed { ape_keys } => ape_keys.contains(&tag),
            ContainerCodecState::Flac { vorbis_keys } => vorbis_keys.contains(&tag),
            ContainerCodecState::Mp3 { frame_ids, txxx_keys } => {
                frame_ids.iter().any(|(_, name)| *name == tag)
                    || txxx_keys
                        .iter()
                        .any(|k| k.eq_ignore_ascii_case(&tag.replace('_', "")))
            }
            ContainerCodecState::Mp4 {
                ilst_atoms,
                freeform_keys,
            } => {
                ilst_atoms.iter().any(|(_, name)| *name == tag)
                    || freeform_keys
                        .iter()
                        .any(|k| k.eq_ignore_ascii_case(&tag.replace('_', "")))
            }
            ContainerCodecState::Matroska { tag_names, .. } => tag_names.contains(&tag),
        }
    }
}

/// Active R16 on-demand codec lease. Keeps the container family's loaded
/// [`ContainerCodecEngine`] resident in `memory_budget` across concurrent
/// workers and unloads/reclaims it when the last active lease drops.
struct ContainerCodecLease {
    engine: Arc<ContainerCodecEngine>,
}

impl ContainerCodecLease {
    fn acquire(container: Container) -> R<Self> {
        let family = ContainerCodecFamily::from_container(container);
        let key = family.module_key();
        let bytes = ContainerCodecEngine::estimated_bytes(family);
        let _guard = ENGINE_LIFECYCLE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (engine, _report) =
            memory_budget::load_module_shared(key, bytes, 0, || ContainerCodecEngine::build(family))
                .map_err(|failure| {
                    format!(
                        "Failed to load on-demand metadata codec engine for {}: needs {} bytes against active memory budget ceiling ({} bytes)",
                        family.family_name(),
                        failure.system_bytes,
                        failure.ceiling
                    )
                })?;
        FAMILY_ACTIVE_LEASES[family.index()].fetch_add(1, Ordering::AcqRel);
        Ok(Self { engine })
    }

    fn family(&self) -> ContainerCodecFamily {
        self.engine.family
    }

    fn supports_tag(&self, tag: &str) -> bool {
        self.engine.supports_tag(tag)
    }

    fn resident_bytes(&self) -> u64 {
        self.engine.resident_bytes
    }

    fn validate_changes(&self, container: Container, changes: &TagChanges) -> R<()> {
        for tag in changes.keys() {
            if !self.supports_tag(tag) || !container.supports(tag) {
                return Err(format!(
                    "The {} container does not carry the {tag} tag",
                    container.name()
                ));
            }
        }
        Ok(())
    }

    fn read_tags(&self, path: &Path, budget: &IoBudget) -> R<TagMap> {
        let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len();
        with_active_engine(&self.engine, || {
            (self.engine.vtable.read_tags)(&mut file, file_len, budget)
        })
    }

    fn extended_fields(&self, path: &Path, budget: &IoBudget) -> R<Value> {
        with_active_engine(&self.engine, || {
            (self.engine.vtable.extended_fields)(path, budget)
        })
    }

    fn write_stream(
        &self,
        source: &Path,
        dst: &mut File,
        changes: &TagChanges,
        options: &Options,
        budget: &IoBudget,
        fields: Option<&Value>,
    ) -> R<u64> {
        let mut src = File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
        let file_len = src
            .metadata()
            .map_err(|e| format!("{}: {e}", source.display()))?
            .len();
        with_active_engine(&self.engine, || {
            (self.engine.vtable.write_stream)(
                &mut src, file_len, dst, changes, options, budget, fields,
            )
        })
    }

    fn strip_stream(&self, source: &Path, dst: &mut File, budget: &IoBudget) -> R<u64> {
        let mut src = File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
        let file_len = src
            .metadata()
            .map_err(|e| format!("{}: {e}", source.display()))?
            .len();
        with_active_engine(&self.engine, || {
            (self.engine.vtable.strip_stream)(&mut src, file_len, dst, budget)
        })
    }
}

impl Drop for ContainerCodecLease {
    fn drop(&mut self) {
        let _guard = ENGINE_LIFECYCLE_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let idx = self.engine.family.index();
        let prev = FAMILY_ACTIVE_LEASES[idx].fetch_sub(1, Ordering::AcqRel);
        if prev <= 1 {
            let _ = memory_budget::unload_shared(self.engine.module_key);
        }
    }
}

fn acquire_container_engine(container: Container) -> R<ContainerCodecLease> {
    ContainerCodecLease::acquire(container)
}

// These are operator, device and encoding fields. Authored artist, title,
// copyright, comment and release date are content and remain editable.
fn identity_field(name: &str) -> bool {
    let name = name.rsplit([':', '.', '/']).next().unwrap_or(name);
    let mut key = [0; 64];
    let mut len = 0;
    for byte in name.bytes().filter(u8::is_ascii_alphanumeric) {
        if len == key.len() {
            return false;
        }
        key[len] = byte.to_ascii_uppercase();
        len += 1;
    }
    matches!(
        &key[..len],
        b"ENCODER"
            | b"ENCODEDBY"
            | b"ENCODINGTOOL"
            | b"ENCODERSETTINGS"
            | b"ENCODINGSETTINGS"
            | b"ENCODINGAPPLICATION"
            | b"ENCODINGLIBRARY"
            | b"ENCODINGTIME"
            | b"ENCODEROPTIONS"
            | b"WRITINGAPP"
            | b"MUXINGAPP"
            | b"SOFTWARE"
            | b"TOOL"
            | b"VENDOR"
            | b"CREATOR"
            | b"CREATORTOOL"
            | b"ORIGINATOR"
            | b"ORIGINATORREFERENCE"
            | b"OPERATOR"
            | b"USER"
            | b"USERNAME"
            | b"USERID"
            | b"OWNER"
            | b"HOST"
            | b"HOSTNAME"
            | b"DEVICE"
            | b"SERIAL"
            | b"SERIALNUMBER"
            | b"DEVICESERIALNUMBER"
            | b"LOCATION"
            | b"GPS"
            | b"CREATIONTIME"
            | b"MODIFICATIONTIME"
            | b"DATEENCODED"
            | b"TAGGINGTIME"
            | b"ENCODEDBYURL"
            | b"PROVENANCE"
            | b"CONTENTCREDENTIALS"
            | b"SIGNATURE"
            | b"WATERMARK"
            | b"C2PA"
            | b"AUTHOR"
            | b"ENGINEER"
            | b"RECORDEDBY"
    )
}
